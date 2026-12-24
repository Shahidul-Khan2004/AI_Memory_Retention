"""Exact dependency-aware replay and fair baseline comparison for neural addition.

Column index convention:
    Column 0 is the units (rightmost) column. Indexing proceeds right to left
    up to column ``width - 1`` (most significant digit). The outgoing carry from
    the most significant column is stored separately as ``final_carry``.

Decision boundary (exact replay):
    Look at ``solve_exact_replay``: the equality check
    ``cached_record.inputs == current_inputs`` happens BEFORE ``solver.predict``.
    When equal, the cached record is reused and the neural network is never called.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .model import AdditionColumnNet

DEFAULT_ATOL = 1e-6
DEFAULT_RTOL = 0.0
METHOD_FRESH = "fresh"
METHOD_EDITED_ONLY = "edited_column_only"
METHOD_EXACT_REPLAY = "exact_replay"


@dataclass(frozen=True)
class ColumnRecord:
    """Immutable record of one neural column evaluation."""

    inputs: tuple[int, int, int]
    predicted_total: int
    digit: int
    carry_in: int
    carry_out: int
    confidence: float
    logits: tuple[float, ...]
    hidden: tuple[float, ...]

    def to_dict(self, *, include_vectors: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "inputs": list(self.inputs),
            "predicted_total": self.predicted_total,
            "digit": self.digit,
            "carry_in": self.carry_in,
            "carry_out": self.carry_out,
            "confidence": round(self.confidence, 6),
        }
        if include_vectors:
            payload["logits"] = list(self.logits)
            payload["hidden"] = list(self.hidden)
        return payload


@dataclass(frozen=True)
class SolveCache:
    """Immutable trace cache tied to a specific checkpoint digest, width, and problem."""

    model_sha256: str
    width: int
    original_a: str
    original_b: str
    columns: tuple[ColumnRecord, ...]
    final_carry: int
    answer_digits: str
    answer_int: int

    def estimate_bytes(self) -> dict[str, int]:
        """Measure cache size under two clearly defined scopes (single problem cache)."""
        # Scope 1: canonical JSON bytes of full records including logits & hidden vectors.
        json_payload = {
            "model_sha256": self.model_sha256,
            "width": self.width,
            "original_a": self.original_a,
            "original_b": self.original_b,
            "final_carry": self.final_carry,
            "columns": [col.to_dict(include_vectors=True) for col in self.columns],
        }
        canonical_json_bytes = len(
            json.dumps(json_payload, separators=(",", ":")).encode("utf-8")
        )
        # Scope 2: raw float32 equivalent for hidden[32] + logits[20] per column
        # plus 5 small int32 metadata fields per column (inputs a,b,cin + total + cout).
        raw_column_payload_bytes = self.width * ((32 + 20) * 4 + 5 * 4)
        # Scope 3: shallow Python tuple/object footprint of columns and float tuples.
        python_object_bytes = (
            sys.getsizeof(self)
            + sys.getsizeof(self.columns)
            + sum(
                sys.getsizeof(col)
                + sys.getsizeof(col.inputs)
                + sys.getsizeof(col.logits)
                + sys.getsizeof(col.hidden)
                for col in self.columns
            )
        )
        return {
            "canonical_json_bytes_with_vectors": canonical_json_bytes,
            "raw_float32_int32_payload_bytes": raw_column_payload_bytes,
            "python_container_shallow_bytes": python_object_bytes,
        }


@dataclass(frozen=True)
class SolveResult:
    """Result and execution counters for one solver path."""

    method: str
    operand_a: str
    operand_b: str
    columns: tuple[ColumnRecord, ...]
    final_carry: int
    answer_digits: str
    answer_full: str
    answer_int: int
    decisions: tuple[str, ...]
    reasons: tuple[str, ...]
    model_calls: int
    evaluated_rows: int
    execution_mode: str = "measured_execution"
    intentionally_unsafe: bool = False


@dataclass(frozen=True)
class EditSpec:
    """Validated description of a single-digit edit (or explicit no-op)."""

    original_a: str
    original_b: str
    new_a: str
    new_b: str
    width: int
    is_noop: bool
    operand_name: str | None
    string_index: int | None
    column_from_right: int | None
    old_digit: int | None
    new_digit: int | None


@dataclass(frozen=True)
class AuditResult:
    """Post-execution oracle verification and audit-only hidden-state diagnostics."""

    expected_original_int: int
    expected_edited_int: int
    original_correct: bool
    fresh_correct: bool
    edited_only_correct: bool
    edited_only_agrees_with_fresh: bool
    replay_correct: bool
    replay_agrees_with_fresh: bool
    replay_trace_exact_match: bool
    replay_hidden_within_tol: bool
    replay_logits_within_tol: bool
    max_abs_hidden_diff: float
    max_abs_logit_diff: float
    atol: float
    rtol: float
    first_mismatch: str | None
    call_count_matches_run_decisions: bool
    audit_only_hidden_changes: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class EditComparison:
    """Bundle tying together the immutable original cache, three edited runs, and audit."""

    edit: EditSpec
    original_cache: SolveCache
    original_solve_calls: int
    original_solve_rows: int
    fresh: SolveResult
    edited_only: SolveResult
    replay: SolveResult
    audit: AuditResult


def _is_ascii_digits(text: str) -> bool:
    return bool(text) and all("0" <= ch <= "9" for ch in text)


def validate_operands(a: str, b: str) -> int:
    """Validate two equal-width nonempty ASCII decimal digit strings."""
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("Operands must be strings so leading zeros are preserved.")
    if not _is_ascii_digits(a) or not _is_ascii_digits(b):
        raise ValueError("Operands must contain only ASCII digits 0-9 and be nonempty.")
    if len(a) != len(b):
        raise ValueError(
            f"Operands must have equal fixed width: got len(a)={len(a)}, len(b)={len(b)}."
        )
    return len(a)


def validate_single_digit_edit(
    a: str,
    b: str,
    new_a: str,
    new_b: str,
    *,
    allow_noop: bool = False,
) -> EditSpec:
    """Validate a fixed-width single-digit edit (rejecting multi-digit or two-operand edits)."""
    width = validate_operands(a, b)
    new_width = validate_operands(new_a, new_b)
    if new_width != width:
        raise ValueError(
            f"Operand width changed from {width} to {new_width}; keep width fixed."
        )

    diffs_a = [idx for idx in range(width) if a[idx] != new_a[idx]]
    diffs_b = [idx for idx in range(width) if b[idx] != new_b[idx]]

    if len(diffs_a) == 0 and len(diffs_b) == 0:
        if not allow_noop:
            raise ValueError(
                "No digit changed (no-op). Single-edit benchmark requires exactly one changed digit."
            )
        return EditSpec(
            original_a=a,
            original_b=b,
            new_a=new_a,
            new_b=new_b,
            width=width,
            is_noop=True,
            operand_name=None,
            string_index=None,
            column_from_right=None,
            old_digit=None,
            new_digit=None,
        )

    if diffs_a and diffs_b:
        raise ValueError("Both operands changed; edit exactly one digit in one operand.")
    if len(diffs_a) + len(diffs_b) != 1:
        raise ValueError(
            f"Multiple digits changed (a:{len(diffs_a)}, b:{len(diffs_b)}); "
            "edit exactly one digit."
        )

    if diffs_a:
        operand_name = "a"
        string_index = diffs_a[0]
        old_digit = int(a[string_index])
        new_digit = int(new_a[string_index])
    else:
        operand_name = "b"
        string_index = diffs_b[0]
        old_digit = int(b[string_index])
        new_digit = int(new_b[string_index])

    col_from_right = width - 1 - string_index
    return EditSpec(
        original_a=a,
        original_b=b,
        new_a=new_a,
        new_b=new_b,
        width=width,
        is_noop=False,
        operand_name=operand_name,
        string_index=string_index,
        column_from_right=col_from_right,
        old_digit=old_digit,
        new_digit=new_digit,
    )


def format_digits(columns_lsb_to_msb: tuple[ColumnRecord, ...] | list[ColumnRecord]) -> str:
    """Join fixed-width output digits from most significant column to units column."""
    return "".join(str(col.digit) for col in reversed(columns_lsb_to_msb))


def format_answer_display(final_carry: int, answer_digits: str) -> tuple[str, int]:
    """Return (overflow_aware_string, integer_value) keeping final carry explicit."""
    full_str = f"{final_carry}{answer_digits}" if final_carry else answer_digits
    return full_str, int(f"{final_carry}{answer_digits}")


class ColumnModelWrapper:
    """Instrumented single-row neural column executor.

    Counts actual model calls and evaluated column rows at the exact boundary
    immediately before ``self.model(x)``. Reused columns never enter ``predict``.
    """

    def __init__(
        self,
        model: AdditionColumnNet,
        model_sha256: str,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.model_sha256 = model_sha256
        self.device = torch.device(device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model_calls = 0
        self.evaluated_rows = 0

    def reset_counters(self) -> None:
        self.model_calls = 0
        self.evaluated_rows = 0

    def snapshot_counters(self) -> tuple[int, int]:
        return self.model_calls, self.evaluated_rows

    def predict(self, inputs: tuple[int, int, int]) -> ColumnRecord:
        """Run exactly one column row through the frozen neural network."""
        a, b, carry_in = inputs
        x = torch.tensor([[float(a), float(b), float(carry_in)]], dtype=torch.float32, device=self.device)
        rows = int(x.shape[0])

        # Actual neural execution boundary: both counters advance here.
        self.model_calls += 1
        self.evaluated_rows += rows
        with torch.inference_mode():
            logits, hidden = self.model(x)

        logits_row = logits[0]
        hidden_row = hidden[0]
        predicted_total = int(torch.argmax(logits_row).item())
        probs = torch.softmax(logits_row, dim=0)
        confidence = float(probs[predicted_total].item())
        # Python derives digit and outgoing carry from the network's predicted total class.
        digit = predicted_total % 10
        carry_out = predicted_total // 10
        return ColumnRecord(
            inputs=(a, b, carry_in),
            predicted_total=predicted_total,
            digit=digit,
            carry_in=carry_in,
            carry_out=carry_out,
            confidence=confidence,
            logits=tuple(float(v) for v in logits_row.detach().cpu().tolist()),
            hidden=tuple(float(v) for v in hidden_row.detach().cpu().tolist()),
        )


def build_original_cache(
    solver: ColumnModelWrapper,
    a: str,
    b: str,
) -> tuple[SolveCache, int, int]:
    """Solve the original problem once with fresh neural calls and return an immutable cache."""
    fresh = solve_fresh(solver, a, b)
    cache = SolveCache(
        model_sha256=solver.model_sha256,
        width=len(a),
        original_a=a,
        original_b=b,
        columns=fresh.columns,
        final_carry=fresh.final_carry,
        answer_digits=fresh.answer_digits,
        answer_int=fresh.answer_int,
    )
    return cache, fresh.model_calls, fresh.evaluated_rows


def _check_cache_compatible(
    solver: ColumnModelWrapper,
    cache: SolveCache,
    width: int,
) -> None:
    if cache.model_sha256 != solver.model_sha256:
        raise ValueError(
            "Cache invalidated: checkpoint SHA-256 mismatch "
            f"(cache={cache.model_sha256[:12]}..., solver={solver.model_sha256[:12]}...)."
        )
    if cache.width != width or len(cache.columns) != width:
        raise ValueError(
            f"Cache invalidated: width mismatch (cache={cache.width}, problem={width})."
        )


def solve_fresh(
    solver: ColumnModelWrapper,
    a: str,
    b: str,
) -> SolveResult:
    """Method 1: run the neural network on every column from units upward."""
    validate_operands(a, b)
    start_calls, start_rows = solver.snapshot_counters()

    carry = 0
    columns: list[ColumnRecord] = []
    decisions: list[str] = []
    reasons: list[str] = []

    for col, (da, db) in enumerate(zip(reversed(a), reversed(b))):
        current_inputs = (int(da), int(db), carry)
        record = solver.predict(current_inputs)
        columns.append(record)
        decisions.append("RUN")
        reasons.append(f"fresh solve always runs column {col} with {current_inputs}")
        carry = record.carry_out

    final_carry = carry
    answer_digits = format_digits(columns)
    answer_full, answer_int = format_answer_display(final_carry, answer_digits)
    end_calls, end_rows = solver.snapshot_counters()
    return SolveResult(
        method=METHOD_FRESH,
        operand_a=a,
        operand_b=b,
        columns=tuple(columns),
        final_carry=final_carry,
        answer_digits=answer_digits,
        answer_full=answer_full,
        answer_int=answer_int,
        decisions=tuple(decisions),
        reasons=tuple(reasons),
        model_calls=end_calls - start_calls,
        evaluated_rows=end_rows - start_rows,
        execution_mode="measured_execution",
        intentionally_unsafe=False,
    )


def solve_edited_column_only(
    solver: ColumnModelWrapper,
    cache: SolveCache,
    new_a: str,
    new_b: str,
    *,
    allow_noop: bool = False,
) -> SolveResult:
    """Method 2 (intentionally unsafe): recompute only the edited column.

    Executes the edited column directly using its correct incoming carry from
    unchanged columns to the right. Keeps every other cached output digit even
    when the outgoing carry changes. If the most significant column was edited,
    uses that column's new final carry.
    """
    edit = validate_single_digit_edit(
        cache.original_a, cache.original_b, new_a, new_b, allow_noop=allow_noop
    )
    _check_cache_compatible(solver, cache, edit.width)
    start_calls, start_rows = solver.snapshot_counters()

    columns = list(cache.columns)
    decisions: list[str] = []
    reasons: list[str] = []
    final_carry = cache.final_carry

    rev_a = new_a[::-1]
    rev_b = new_b[::-1]

    for col in range(edit.width):
        if not edit.is_noop and col == edit.column_from_right:
            # Columns strictly to the right are unchanged, so carry_in matches the original trace.
            carry_in = 0 if col == 0 else cache.columns[col].carry_in
            current_inputs = (int(rev_a[col]), int(rev_b[col]), carry_in)
            record = solver.predict(current_inputs)
            columns[col] = record
            decisions.append("RUN")
            reasons.append(f"edited column {col} executed with {current_inputs}")
            if col == edit.width - 1:
                final_carry = record.carry_out
        else:
            decisions.append("STALE_REUSE")
            reasons.append(
                "kept original cached digit without checking incoming carry"
            )

    answer_digits = format_digits(columns)
    answer_full, answer_int = format_answer_display(final_carry, answer_digits)
    end_calls, end_rows = solver.snapshot_counters()
    return SolveResult(
        method=METHOD_EDITED_ONLY,
        operand_a=new_a,
        operand_b=new_b,
        columns=tuple(columns),
        final_carry=final_carry,
        answer_digits=answer_digits,
        answer_full=answer_full,
        answer_int=answer_int,
        decisions=tuple(decisions),
        reasons=tuple(reasons),
        model_calls=end_calls - start_calls,
        evaluated_rows=end_rows - start_rows,
        execution_mode="measured_execution",
        intentionally_unsafe=True,
    )


def solve_exact_replay(
    solver: ColumnModelWrapper,
    cache: SolveCache,
    new_a: str,
    new_b: str,
) -> SolveResult:
    """Method 3: exact dependency-aware replay using pre-execution triple equality."""
    width = validate_operands(new_a, new_b)
    _check_cache_compatible(solver, cache, width)
    start_calls, start_rows = solver.snapshot_counters()

    carry = 0
    columns: list[ColumnRecord] = []
    decisions: list[str] = []
    reasons: list[str] = []

    for col, (da, db) in enumerate(zip(reversed(new_a), reversed(new_b))):
        current_inputs = (int(da), int(db), carry)
        cached = cache.columns[col]

        # Exact pre-execution reuse branch: skip neural inference iff the full triple matches.
        if cached.inputs == current_inputs:
            columns.append(cached)
            decisions.append("REUSE")
            reasons.append(
                f"exact match: current triple {current_inputs} equals cached {cached.inputs}"
            )
            carry = cached.carry_out
        else:
            record = solver.predict(current_inputs)
            columns.append(record)
            decisions.append("RUN")
            reasons.append(_describe_input_change(cached.inputs, current_inputs))
            carry = record.carry_out

    final_carry = carry
    answer_digits = format_digits(columns)
    answer_full, answer_int = format_answer_display(final_carry, answer_digits)
    end_calls, end_rows = solver.snapshot_counters()
    return SolveResult(
        method=METHOD_EXACT_REPLAY,
        operand_a=new_a,
        operand_b=new_b,
        columns=tuple(columns),
        final_carry=final_carry,
        answer_digits=answer_digits,
        answer_full=answer_full,
        answer_int=answer_int,
        decisions=tuple(decisions),
        reasons=tuple(reasons),
        model_calls=end_calls - start_calls,
        evaluated_rows=end_rows - start_rows,
        execution_mode="measured_execution",
        intentionally_unsafe=False,
    )


def _describe_input_change(
    old_inputs: tuple[int, int, int],
    new_inputs: tuple[int, int, int],
) -> str:
    changes: list[str] = []
    if old_inputs[0] != new_inputs[0]:
        changes.append(f"digit_a {old_inputs[0]}->{new_inputs[0]}")
    if old_inputs[1] != new_inputs[1]:
        changes.append(f"digit_b {old_inputs[1]}->{new_inputs[1]}")
    if old_inputs[2] != new_inputs[2]:
        changes.append(f"carry_in {old_inputs[2]}->{new_inputs[2]}")
    return "input changed (" + ", ".join(changes) + ")"


def _compare_vectors(
    got: tuple[float, ...],
    ref: tuple[float, ...],
    atol: float,
    rtol: float,
) -> tuple[bool, float]:
    if len(got) != len(ref):
        return False, float("inf")
    max_diff = 0.0
    within = True
    for g, r in zip(got, ref):
        diff = abs(g - r)
        if diff > max_diff:
            max_diff = diff
        if diff > atol + rtol * abs(r):
            within = False
    return within, max_diff


def _audit_hidden_pair(
    before: tuple[float, ...],
    after: tuple[float, ...],
    tolerance: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    """Audit-only comparison between independent original and fresh hidden vectors."""
    changed = 0
    pos_to_pos = 0
    pos_to_zero = 0
    zero_to_pos = 0
    zero_to_zero = 0
    max_abs_diff = 0.0

    for old_v, new_v in zip(before, after):
        diff = abs(new_v - old_v)
        if diff > max_abs_diff:
            max_abs_diff = diff
        if diff > tolerance:
            changed += 1
        old_pos = old_v > tolerance
        new_pos = new_v > tolerance
        if old_pos and new_pos:
            pos_to_pos += 1
        elif old_pos and not new_pos:
            pos_to_zero += 1
        elif not old_pos and new_pos:
            zero_to_pos += 1
        else:
            zero_to_zero += 1

    return {
        "audit_only": True,
        "changed_count": changed,
        "total_units": len(before),
        "pos_to_pos": pos_to_pos,
        "pos_to_zero": pos_to_zero,
        "zero_to_pos": zero_to_pos,
        "zero_to_zero": zero_to_zero,
        "max_abs_diff": max_abs_diff,
        "tolerance": tolerance,
    }


def audit_edit_comparison(
    edit: EditSpec,
    original_cache: SolveCache,
    fresh: SolveResult,
    edited_only: SolveResult,
    replay: SolveResult,
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> AuditResult:
    """Verify all three methods independently AFTER execution finishes.

    Never called inside any solver path. Hidden activation comparisons are built
    strictly from the independent original cache and fresh trace and flagged
    ``audit_only=True`` so they cannot be confused with a reuse trigger.
    """
    expected_orig = int(edit.original_a) + int(edit.original_b)
    expected_edited = int(edit.new_a) + int(edit.new_b)

    original_correct = original_cache.answer_int == expected_orig
    fresh_correct = fresh.answer_int == expected_edited
    edited_only_correct = edited_only.answer_int == expected_edited
    edited_only_agrees = edited_only.answer_int == fresh.answer_int
    replay_correct = replay.answer_int == expected_edited
    replay_agrees = replay.answer_int == fresh.answer_int

    first_mismatch: str | None = None
    trace_exact = replay.final_carry == fresh.final_carry
    if not trace_exact and first_mismatch is None:
        first_mismatch = (
            f"final_carry mismatch: replay={replay.final_carry}, fresh={fresh.final_carry}"
        )

    hidden_ok = True
    logits_ok = True
    max_hidden_diff = 0.0
    max_logit_diff = 0.0
    audit_hidden: list[dict[str, Any]] = []

    for col in range(edit.width):
        prev_col = original_cache.columns[col]
        got_col = replay.columns[col]
        ref_col = fresh.columns[col]

        if (
            got_col.inputs != ref_col.inputs
            or got_col.predicted_total != ref_col.predicted_total
            or got_col.digit != ref_col.digit
            or got_col.carry_in != ref_col.carry_in
            or got_col.carry_out != ref_col.carry_out
        ):
            trace_exact = False
            if first_mismatch is None:
                first_mismatch = (
                    f"col {col} mismatch: replay={(got_col.inputs, got_col.predicted_total)} "
                    f"vs fresh={(ref_col.inputs, ref_col.predicted_total)}"
                )

        h_ok, h_diff = _compare_vectors(got_col.hidden, ref_col.hidden, atol, rtol)
        l_ok, l_diff = _compare_vectors(got_col.logits, ref_col.logits, atol, rtol)
        max_hidden_diff = max(max_hidden_diff, h_diff)
        max_logit_diff = max(max_logit_diff, l_diff)
        if not h_ok:
            hidden_ok = False
            if first_mismatch is None:
                first_mismatch = f"col {col} hidden diff {h_diff:.3e} > atol={atol}, rtol={rtol}"
        if not l_ok:
            logits_ok = False
            if first_mismatch is None:
                first_mismatch = f"col {col} logits diff {l_diff:.3e} > atol={atol}, rtol={rtol}"

        # Audit-only diagnostic: compare independent original vs fresh hidden states.
        audit_hidden.append(_audit_hidden_pair(prev_col.hidden, ref_col.hidden, tolerance=atol))

    expected_run_count = sum(1 for d in replay.decisions if d == "RUN")
    call_count_ok = (
        replay.model_calls == expected_run_count
        and replay.evaluated_rows == expected_run_count
        and fresh.model_calls == edit.width
        and fresh.evaluated_rows == edit.width
        and edited_only.model_calls == (0 if edit.is_noop else 1)
        and edited_only.evaluated_rows == (0 if edit.is_noop else 1)
    )

    if not call_count_ok and first_mismatch is None:
        first_mismatch = (
            f"counter mismatch: replay=({replay.model_calls},{replay.evaluated_rows}) "
            f"expected={expected_run_count}"
        )

    return AuditResult(
        expected_original_int=expected_orig,
        expected_edited_int=expected_edited,
        original_correct=original_correct,
        fresh_correct=fresh_correct,
        edited_only_correct=edited_only_correct,
        edited_only_agrees_with_fresh=edited_only_agrees,
        replay_correct=replay_correct,
        replay_agrees_with_fresh=replay_agrees,
        replay_trace_exact_match=trace_exact,
        replay_hidden_within_tol=hidden_ok,
        replay_logits_within_tol=logits_ok,
        max_abs_hidden_diff=max_hidden_diff,
        max_abs_logit_diff=max_logit_diff,
        atol=atol,
        rtol=rtol,
        first_mismatch=first_mismatch,
        call_count_matches_run_decisions=call_count_ok,
        audit_only_hidden_changes=tuple(audit_hidden),
    )


def run_edit_comparison(
    solver: ColumnModelWrapper,
    a: str,
    b: str,
    new_a: str,
    new_b: str,
    *,
    allow_noop: bool = False,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> EditComparison:
    """Build original cache once, execute all three paths independently, then audit."""
    edit = validate_single_digit_edit(a, b, new_a, new_b, allow_noop=allow_noop)
    cache, orig_calls, orig_rows = build_original_cache(solver, a, b)

    # All three methods run independently; replay and edited_only read the same immutable cache.
    replay_result = solve_exact_replay(solver, cache, new_a, new_b)
    edited_only_result = solve_edited_column_only(
        solver, cache, new_a, new_b, allow_noop=allow_noop
    )
    fresh_result = solve_fresh(solver, new_a, new_b)

    audit = audit_edit_comparison(
        edit, cache, fresh_result, edited_only_result, replay_result, atol=atol, rtol=rtol
    )
    return EditComparison(
        edit=edit,
        original_cache=cache,
        original_solve_calls=orig_calls,
        original_solve_rows=orig_rows,
        fresh=fresh_result,
        edited_only=edited_only_result,
        replay=replay_result,
        audit=audit,
    )


def serialize_comparison_case(
    comparison: EditComparison,
    *,
    case_id: str,
    title: str,
    summary: str,
    category: str = "showcase",
) -> dict[str, Any]:
    """Convert an EditComparison into JSON-safe trace data for the offline HTML report."""
    edit = comparison.edit
    cache = comparison.original_cache
    steps: list[dict[str, Any]] = []

    for col in range(edit.width):
        prev = cache.columns[col]
        rep = comparison.replay.columns[col]
        naive_col = comparison.edited_only.columns[col]
        audit_h = comparison.audit.audit_only_hidden_changes[col]
        steps.append(
            {
                "col": col,
                "place": _place_label(col),
                "old_inputs": list(prev.inputs),
                "new_inputs": list(rep.inputs),
                "old_total": prev.predicted_total,
                "new_total": rep.predicted_total,
                "old_digit": prev.digit,
                "new_digit": rep.digit,
                "old_carry_in": prev.carry_in,
                "new_carry_in": rep.carry_in,
                "old_carry_out": prev.carry_out,
                "new_carry_out": rep.carry_out,
                "new_confidence": round(rep.confidence, 4),
                "decision": comparison.replay.decisions[col],
                "reason": comparison.replay.reasons[col],
                "naive_digit": naive_col.digit,
                "naive_decision": comparison.edited_only.decisions[col],
                "is_edited_col": (not edit.is_noop and col == edit.column_from_right),
                "audit_only_hidden_changed": audit_h["changed_count"],
                "audit_only_hidden_total": audit_h["total_units"],
                "audit_only_pos_to_pos": audit_h["pos_to_pos"],
                "audit_only_pos_to_zero": audit_h["pos_to_zero"],
                "audit_only_zero_to_pos": audit_h["zero_to_pos"],
                "audit_only_zero_to_zero": audit_h["zero_to_zero"],
            }
        )

    return {
        "id": case_id,
        "title": title,
        "summary": summary,
        "category": category,
        "width": edit.width,
        "is_noop": edit.is_noop,
        "original_a": edit.original_a,
        "original_b": edit.original_b,
        "new_a": edit.new_a,
        "new_b": edit.new_b,
        "edit_operand": edit.operand_name,
        "edit_string_index": edit.string_index,
        "edit_col": edit.column_from_right,
        "old_digit": edit.old_digit,
        "new_digit": edit.new_digit,
        "original_answer_digits": cache.answer_digits,
        "original_final_carry": cache.final_carry,
        "original_answer_full": format_answer_display(cache.final_carry, cache.answer_digits)[0],
        "original_answer_int": cache.answer_int,
        "original_solve_calls": comparison.original_solve_calls,
        "expected_int": comparison.audit.expected_edited_int,
        "fresh": {
            "answer_digits": comparison.fresh.answer_digits,
            "final_carry": comparison.fresh.final_carry,
            "answer_full": comparison.fresh.answer_full,
            "answer_int": comparison.fresh.answer_int,
            "calls": comparison.fresh.model_calls,
            "rows": comparison.fresh.evaluated_rows,
            "correct": comparison.audit.fresh_correct,
        },
        "edited_only": {
            "answer_digits": comparison.edited_only.answer_digits,
            "final_carry": comparison.edited_only.final_carry,
            "answer_full": comparison.edited_only.answer_full,
            "answer_int": comparison.edited_only.answer_int,
            "calls": comparison.edited_only.model_calls,
            "rows": comparison.edited_only.evaluated_rows,
            "correct": comparison.audit.edited_only_correct,
            "agrees_with_fresh": comparison.audit.edited_only_agrees_with_fresh,
            "intentionally_unsafe": True,
        },
        "replay": {
            "answer_digits": comparison.replay.answer_digits,
            "final_carry": comparison.replay.final_carry,
            "answer_full": comparison.replay.answer_full,
            "answer_int": comparison.replay.answer_int,
            "calls": comparison.replay.model_calls,
            "rows": comparison.replay.evaluated_rows,
            "correct": comparison.audit.replay_correct,
            "agrees_with_fresh": comparison.audit.replay_agrees_with_fresh,
            "trace_exact_match": comparison.audit.replay_trace_exact_match,
            "hidden_within_tol": comparison.audit.replay_hidden_within_tol,
            "logits_within_tol": comparison.audit.replay_logits_within_tol,
            "max_abs_hidden_diff": comparison.audit.max_abs_hidden_diff,
            "max_abs_logit_diff": comparison.audit.max_abs_logit_diff,
        },
        "first_mismatch": comparison.audit.first_mismatch,
        "steps": steps,
    }


def _place_label(col: int) -> str:
    names = {0: "Units", 1: "Tens", 2: "Hundreds", 3: "Thousands"}
    return names.get(col, f"10^{col}")
