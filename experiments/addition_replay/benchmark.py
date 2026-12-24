"""Reproducible benchmark, provenance manifest, and isolated latency timing."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from .model import (
    EXPECTED_PARAMETER_COUNT,
    count_trainable_parameters,
    verify_model_on_dataset,
)
from .replay import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    METHOD_EDITED_ONLY,
    METHOD_EXACT_REPLAY,
    METHOD_FRESH,
    ColumnModelWrapper,
    SolveCache,
    build_original_cache,
    run_edit_comparison,
    serialize_comparison_case,
    solve_edited_column_only,
    solve_exact_replay,
    solve_fresh,
    validate_single_digit_edit,
)

DEFAULT_WIDTH = 16
DEFAULT_TRIALS = 1000
DEFAULT_SEED = 42
DEFAULT_WARMUP_EDITS = 50
DEFAULT_TIMING_REPEATS = 3

SAMPLING_PROTOCOL = (
    "historical_sandbox_03_rng: random.Random(seed); for each trial, draw "
    "a=str(rng.randrange(10**width)).zfill(width), "
    "b=str(rng.randrange(10**width)).zfill(width), "
    "which=rng.randrange(2), pos=rng.randrange(width), "
    "digit=str((int(operands[which][pos])+rng.randrange(1,10))%10); "
    "leading zeros allowed; every edit changes exactly one digit and the true sum."
)

# Historical reference values from the student's earlier CPU run (for comparison only; never substituted).
HISTORICAL_REFERENCE = {
    "source": "sandbox/03_replay/reference_run.txt (21 Dec 2026 CPU run)",
    "width": 16,
    "trials": 1000,
    "seed": 42,
    "edited_only_wrong_answers": 344,
    "edited_only_execution_mode": "simulated",
    "exact_replay_correct": 1000,
    "exact_replay_total_calls": 1377,
    "fresh_total_calls": 16000,
    "exact_replay_calls_per_edit": 1.377,
    "exact_replay_pct_skipped": 91.39,
    "timing_measured": False,
    "historical_checkpoint_logged_loss": 0.190034,
    "historical_checkpoint_cpu_eval_loss": 0.189634,
}

SHOWCASE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "edit_125",
        "title": "128 -> 125 (carry changes)",
        "summary": (
            "Changing 8 to 5 drops the units carry from 1 to 0, so the tens column "
            "must rerun. Keeping the old tens digit produces 379 instead of 369."
        ),
        "a": "128",
        "b": "244",
        "new_a": "125",
        "new_b": "244",
        "category": "primary",
        "allow_noop": False,
    },
    {
        "id": "edit_127",
        "title": "128 -> 127 (carry unchanged)",
        "summary": (
            "Changing 8 to 7 at the exact same position keeps the units carry at 1. "
            "Tens and hundreds see identical triples and skip neural execution."
        ),
        "a": "128",
        "b": "244",
        "new_a": "127",
        "new_b": "244",
        "category": "primary",
        "allow_noop": False,
    },
    {
        "id": "overflow_0999",
        "title": "0999 + 0000 -> +0001 (cascade)",
        "summary": (
            "A single units edit ripples through two 9s into the leading zero "
            "(0 + 0 + 1 = 1), giving 1000 with final carry 0. Naive gives 990."
        ),
        "a": "0999",
        "b": "0000",
        "new_a": "0999",
        "new_b": "0001",
        "category": "showcase",
        "allow_noop": False,
    },
    {
        "id": "nines_16_up",
        "title": "16 nines + 0 -> + 1",
        "summary": "Worst-case carry cascade from units across all 16 columns into overflow.",
        "a": "9999999999999999",
        "b": "0000000000000000",
        "new_a": "9999999999999999",
        "new_b": "0000000000000001",
        "category": "stress",
        "allow_noop": False,
    },
    {
        "id": "nines_16_down",
        "title": "16 nines + 1 -> + 0",
        "summary": "Reverse 16-column cascade clears the carry at every column.",
        "a": "9999999999999999",
        "b": "0000000000000001",
        "new_a": "9999999999999999",
        "new_b": "0000000000000000",
        "category": "stress",
        "allow_noop": False,
    },
    {
        "id": "msb_edit",
        "title": "128 -> 928 (MSB edit)",
        "summary": (
            "Editing the leftmost column updates final carry from 0 to 1. "
            "Both naive (with MSB final-carry rule) and exact replay run 1 of 3 calls."
        ),
        "a": "128",
        "b": "244",
        "new_a": "928",
        "new_b": "244",
        "category": "edge",
        "allow_noop": False,
    },
    {
        "id": "leading_zero",
        "title": "0012 -> 0019 (leading zeros)",
        "summary": (
            "Leading zeros stay preserved in parsing and display. "
            "The edit raises units carry 0 -> 1 and updates the tens digit."
        ),
        "a": "0012",
        "b": "0034",
        "new_a": "0019",
        "new_b": "0034",
        "category": "edge",
        "allow_noop": False,
    },
    {
        "id": "noop_case",
        "title": "128 + 244 (no-op)",
        "summary": (
            "Unchanged input (excluded from the 1-edit benchmark). "
            "Every column triple matches the cache, so exact replay makes 0 neural calls."
        ),
        "a": "128",
        "b": "244",
        "new_a": "128",
        "new_b": "244",
        "category": "noop",
        "allow_noop": True,
    },
)


def generate_random_edits(
    *,
    width: int = DEFAULT_WIDTH,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> list[tuple[str, str, str, str]]:
    """Generate deterministic fixed-width single-digit edits matching sandbox/03_replay."""
    if width < 1 or trials < 1:
        raise ValueError("width and trials must be positive integers.")
    rng = random.Random(seed)
    modulus = 10**width
    edits: list[tuple[str, str, str, str]] = []
    for _ in range(trials):
        a = str(rng.randrange(modulus)).zfill(width)
        b = str(rng.randrange(modulus)).zfill(width)
        which = rng.randrange(2)
        pos = rng.randrange(width)
        operands = [a, b]
        target = operands[which]
        digit = str((int(target[pos]) + rng.randrange(1, 10)) % 10)
        operands[which] = target[:pos] + digit + target[pos + 1 :]
        new_a, new_b = operands[0], operands[1]
        validate_single_digit_edit(a, b, new_a, new_b, allow_noop=False)
        edits.append((a, b, new_a, new_b))
    return edits


def hash_edit_list(edits: list[tuple[str, str, str, str]]) -> str:
    """Compute a SHA-256 content hash over the canonical ordered edit list."""
    digest = hashlib.sha256()
    for a, b, new_a, new_b in edits:
        digest.update(f"{a},{b},{new_a},{new_b}\n".encode("utf-8"))
    return digest.hexdigest()


def get_git_metadata(cwd: Path | None = None) -> dict[str, Any]:
    """Read current Git commit and dirty state without failing outside a repo."""
    repo_dir = cwd or Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        short_commit = commit[:7]
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        dirty = bool(porcelain.strip())
    except (OSError, subprocess.CalledProcessError):
        return {
            "commit": "unavailable",
            "short_commit": "unavailable",
            "branch": "unavailable",
            "dirty": None,
        }
    return {
        "commit": commit,
        "short_commit": short_commit,
        "branch": branch,
        "dirty": dirty,
    }


def _percentile_linear(values: list[float], pct: float) -> float:
    """Compute percentile (0..100) using linear interpolation on sorted values."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_latency(
    solver: ColumnModelWrapper,
    edits: list[tuple[str, str, str, str]],
    *,
    warmup_edits: int = DEFAULT_WARMUP_EDITS,
    repeats: int = DEFAULT_TIMING_REPEATS,
) -> dict[str, Any]:
    """Measure isolated per-edit latency and one-time cache creation separately.

    Excludes I/O, printing, oracle checks, and audit hidden-state comparisons.
    Uses identical problems, fixed single-thread CPU (or synchronized CUDA),
    warm-up, monotonic timer, and rotated method ordering.
    """
    device = solver.device
    if device.type == "cpu":
        torch.set_num_threads(1)

    # Precompute immutable original caches outside the per-edit timed region.
    caches: list[SolveCache] = []
    cache_build_ns: list[int] = []

    warmup_count = min(warmup_edits, len(edits))
    for a, b, new_a, new_b in edits[:warmup_count]:
        cache, _, _ = build_original_cache(solver, a, b)
        solve_fresh(solver, new_a, new_b)
        solve_edited_column_only(solver, cache, new_a, new_b)
        solve_exact_replay(solver, cache, new_a, new_b)

    for a, b, _, _ in edits:
        _sync_if_cuda(device)
        t0 = time.perf_counter_ns()
        cache, _, _ = build_original_cache(solver, a, b)
        _sync_if_cuda(device)
        t1 = time.perf_counter_ns()
        cache_build_ns.append(t1 - t0)
        caches.append(cache)

    timings_ns: dict[str, list[int]] = {
        METHOD_FRESH: [],
        METHOD_EDITED_ONLY: [],
        METHOD_EXACT_REPLAY: [],
    }
    methods = (METHOD_FRESH, METHOD_EDITED_ONLY, METHOD_EXACT_REPLAY)

    for rep in range(repeats):
        for idx, ((_, _, new_a, new_b), cache) in enumerate(zip(edits, caches)):
            # Rotate method order across both edit index and repeat to limit ordering bias.
            offset = (idx + rep) % 3
            ordered = methods[offset:] + methods[:offset]
            for method in ordered:
                _sync_if_cuda(device)
                t0 = time.perf_counter_ns()
                if method == METHOD_FRESH:
                    solve_fresh(solver, new_a, new_b)
                elif method == METHOD_EDITED_ONLY:
                    solve_edited_column_only(solver, cache, new_a, new_b)
                else:
                    solve_exact_replay(solver, cache, new_a, new_b)
                _sync_if_cuda(device)
                t1 = time.perf_counter_ns()
                timings_ns[method].append(t1 - t0)

    def _stats(samples_ns: list[int]) -> dict[str, float | int]:
        samples_us = [ns / 1000.0 for ns in samples_ns]
        return {
            "sample_count": len(samples_us),
            "median_us": round(statistics.median(samples_us), 2),
            "p95_us": round(_percentile_linear(samples_us, 95.0), 2),
            "mean_us": round(statistics.fmean(samples_us), 2),
            "total_ms": round(sum(samples_ns) / 1e6, 3),
        }

    return {
        "measured": True,
        "device": str(device),
        "threads": torch.get_num_threads() if device.type == "cpu" else None,
        "precision": "float32",
        "unique_edits": len(edits),
        "warmup_edits": warmup_count,
        "repeats": repeats,
        "order_protocol": "rotated per (edit_index + repeat) % 3",
        "timer": "time.perf_counter_ns",
        "cuda_synchronized": device.type == "cuda",
        "percentile_method": "linear_interpolation",
        "scope_included": [
            "decision checks",
            "digit indexing and triple assembly",
            "model forward calls",
            "record/cache copying and answer assembly",
        ],
        "scope_excluded": [
            "file I/O and printing",
            "oracle arithmetic checks",
            "fresh-vs-replay audit comparisons",
            "hidden activation diagnostics",
            "one-time original solve/cache creation (reported separately)",
        ],
        "one_time_original_solve_cache_creation": _stats(cache_build_ns),
        "methods": {method: _stats(vals) for method, vals in timings_ns.items()},
        "caveat": (
            "For a 788-parameter MLP with batch size 1, Python loop and tensor-creation "
            "overhead are comparable to matrix multiplication time. Fewer column calls "
            "do not prove a practical wall-clock speedup on larger models or batched workloads."
        ),
    }


def run_showcase_cases(
    solver: ColumnModelWrapper,
    *,
    custom_case: tuple[str, str, str, str] | None = None,
) -> list[dict[str, Any]]:
    """Run all standard showcase cases (and optional custom edit) from real traces."""
    cases: list[dict[str, Any]] = []

    if custom_case is not None:
        a, b, new_a, new_b = custom_case
        is_noop = a == new_a and b == new_b
        comp = run_edit_comparison(
            solver, a, b, new_a, new_b, allow_noop=True, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL
        )
        summary = (
            "Custom unchanged input (no-op): every cached triple matches, so 0 neural calls run."
            if is_noop
            else (
                f"Custom single-digit edit on width {comp.edit.width} "
                f"(operand {comp.edit.operand_name}, column {comp.edit.column_from_right}: "
                f"{comp.edit.old_digit} -> {comp.edit.new_digit})."
            )
        )
        cases.append(
            serialize_comparison_case(
                comp,
                case_id="custom_edit",
                title="Custom edit",
                summary=summary,
                category="custom",
            )
        )

    for spec in SHOWCASE_SPECS:
        comp = run_edit_comparison(
            solver,
            spec["a"],
            spec["b"],
            spec["new_a"],
            spec["new_b"],
            allow_noop=spec["allow_noop"],
            atol=DEFAULT_ATOL,
            rtol=DEFAULT_RTOL,
        )
        cases.append(
            serialize_comparison_case(
                comp,
                case_id=spec["id"],
                title=spec["title"],
                summary=spec["summary"],
                category=spec["category"],
            )
        )
    return cases


def run_benchmark(
    solver: ColumnModelWrapper,
    output_dir: Path,
    *,
    width: int = DEFAULT_WIDTH,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
    checkpoint_origin: str = "unspecified",
    checkpoint_fallback_note: str | None = None,
    command_label: str = "python -m experiments.addition_replay benchmark",
    measure_timing: bool = True,
    warmup_edits: int = DEFAULT_WARMUP_EDITS,
    timing_repeats: int = DEFAULT_TIMING_REPEATS,
    custom_case: tuple[str, str, str, str] | None = None,
) -> dict[str, Any]:
    """Execute the full verified benchmark suite and write machine-readable artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if solver.device.type == "cpu":
        torch.set_num_threads(1)

    # Gate the entire run on 200/200 accuracy of the loaded frozen model.
    model_eval = verify_model_on_dataset(solver.model, device=solver.device)
    if not model_eval["passed"]:
        raise RuntimeError(
            f"Loaded model failed single-column gate: "
            f"{model_eval['correct']}/{model_eval['total']} correct."
        )

    # 1. Showcase traces (real execution, never hardcoded).
    showcase_cases = run_showcase_cases(solver, custom_case=custom_case)

    # 2. Historical-protocol 1,000 random single-digit edits.
    edits = generate_random_edits(width=width, trials=trials, seed=seed)
    edit_list_sha256 = hash_edit_list(edits)

    csv_rows: list[dict[str, Any]] = []
    call_histogram: dict[int, int] = {}
    worst_case_calls = -1
    worst_case_comp = None
    worst_case_index = -1

    cache_sizes_json: list[int] = []
    cache_sizes_raw: list[int] = []
    cache_sizes_py: list[int] = []

    original_solve_total_calls = 0
    fresh_correct = 0
    fresh_calls_total = 0
    fresh_rows_total = 0

    naive_correct = 0
    naive_agrees_fresh = 0
    naive_calls_total = 0
    naive_rows_total = 0

    replay_correct = 0
    replay_agrees_fresh = 0
    replay_trace_exact = 0
    replay_hidden_ok = 0
    replay_logits_ok = 0
    replay_calls_total = 0
    replay_rows_total = 0
    call_counter_ok = 0
    max_hidden_diff_overall = 0.0
    max_logit_diff_overall = 0.0
    first_failure_overall: str | None = None

    for idx, (a, b, new_a, new_b) in enumerate(edits):
        comp = run_edit_comparison(
            solver, a, b, new_a, new_b, allow_noop=False, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL
        )
        audit = comp.audit
        sizes = comp.original_cache.estimate_bytes()
        cache_sizes_json.append(sizes["canonical_json_bytes_with_vectors"])
        cache_sizes_raw.append(sizes["raw_float32_int32_payload_bytes"])
        cache_sizes_py.append(sizes["python_container_shallow_bytes"])

        original_solve_total_calls += comp.original_solve_calls
        fresh_correct += int(audit.fresh_correct)
        fresh_calls_total += comp.fresh.model_calls
        fresh_rows_total += comp.fresh.evaluated_rows

        naive_correct += int(audit.edited_only_correct)
        naive_agrees_fresh += int(audit.edited_only_agrees_with_fresh)
        naive_calls_total += comp.edited_only.model_calls
        naive_rows_total += comp.edited_only.evaluated_rows

        replay_correct += int(audit.replay_correct)
        replay_agrees_fresh += int(audit.replay_agrees_with_fresh)
        replay_trace_exact += int(audit.replay_trace_exact_match)
        replay_hidden_ok += int(audit.replay_hidden_within_tol)
        replay_logits_ok += int(audit.replay_logits_within_tol)
        replay_calls_total += comp.replay.model_calls
        replay_rows_total += comp.replay.evaluated_rows
        call_counter_ok += int(audit.call_count_matches_run_decisions)
        max_hidden_diff_overall = max(max_hidden_diff_overall, audit.max_abs_hidden_diff)
        max_logit_diff_overall = max(max_logit_diff_overall, audit.max_abs_logit_diff)
        if audit.first_mismatch is not None and first_failure_overall is None:
            first_failure_overall = f"edit #{idx}: {audit.first_mismatch}"

        k = comp.replay.model_calls
        call_histogram[k] = call_histogram.get(k, 0) + 1
        if k > worst_case_calls:
            worst_case_calls = k
            worst_case_comp = comp
            worst_case_index = idx

        csv_rows.append(
            {
                "index": idx,
                "a": a,
                "b": b,
                "new_a": new_a,
                "new_b": new_b,
                "edit_operand": comp.edit.operand_name,
                "edit_from_right": comp.edit.column_from_right,
                "old_digit": comp.edit.old_digit,
                "new_digit": comp.edit.new_digit,
                "expected": audit.expected_edited_int,
                "edit_only": comp.edited_only.answer_int,
                "replay": comp.replay.answer_int,
                "fresh": comp.fresh.answer_int,
                "edit_only_correct": int(audit.edited_only_correct),
                "replay_correct": int(audit.replay_correct),
                "fresh_correct": int(audit.fresh_correct),
                "replay_trace_exact": int(audit.replay_trace_exact_match),
                "replay_hidden_ok": int(audit.replay_hidden_within_tol),
                "replay_logits_ok": int(audit.replay_logits_within_tol),
                "max_abs_hidden_diff": f"{audit.max_abs_hidden_diff:.3e}",
                "max_abs_logit_diff": f"{audit.max_abs_logit_diff:.3e}",
                "fresh_calls": comp.fresh.model_calls,
                "fresh_rows": comp.fresh.evaluated_rows,
                "edit_only_calls": comp.edited_only.model_calls,
                "edit_only_rows": comp.edited_only.evaluated_rows,
                "replay_calls": comp.replay.model_calls,
                "replay_rows": comp.replay.evaluated_rows,
                "original_solve_calls": comp.original_solve_calls,
            }
        )

    assert worst_case_comp is not None
    worst_case_serialized = serialize_comparison_case(
        worst_case_comp,
        case_id="random_worst_case",
        title=f"Random worst case (#{worst_case_index}, {worst_case_calls}/{width})",
        summary=(
            f"Longest carry propagation observed among the {trials} sampled width-{width} "
            f"edits (edit index {worst_case_index}, {worst_case_calls} of {width} columns recomputed)."
        ),
        category="worst_case",
    )

    # 3. Write per-edit CSV.
    csv_path = out_dir / "edits.csv"
    fieldnames = list(csv_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # 4. Separate timing pass (excluded from audit/verification and I/O).
    if measure_timing:
        timing_result = measure_latency(
            solver,
            edits,
            warmup_edits=warmup_edits,
            repeats=timing_repeats,
        )
    else:
        timing_result = {"measured": False, "note": "timing not measured"}

    # 5. Assemble summary & manifest (no private machine paths).
    def _fraction_skipped(rows: int) -> float:
        return 1.0 - (rows / fresh_rows_total)

    histogram_sorted = {str(k): call_histogram[k] for k in sorted(call_histogram)}
    git_meta = get_git_metadata()

    summary: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "addition_replay_deterministic_baseline",
        "project_title": "Adaptive Computational Memory Retention in Neural Reasoning Systems",
        "research_question": (
            "After editing one digit of a completed addition problem, which neural "
            "computations actually have to run again?"
        ),
        "experimental_status": {
            "stage": "deterministic_baseline",
            "learned_controller": False,
            "lamp_implementation": False,
            "grid_training": False,
            "novelty_claim": False,
            "speedup_claim": False,
            "note": (
                "All 200 valid (a, b, carry_in) triples appear in training; 200/200 verifies "
                "exhaustive local fit rather than unseen generalization. Carry routing and "
                "the exact triple-match reuse policy are hand-coded."
            ),
        },
        "protocol": {
            "width": width,
            "trials": trials,
            "seed": seed,
            "sampling_protocol": SAMPLING_PROTOCOL,
            "edit_list_sha256": edit_list_sha256,
            "noops_included_in_benchmark": False,
            "batch_size": 1,
            "atol": DEFAULT_ATOL,
            "rtol": DEFAULT_RTOL,
            "denominator_note": (
                f"Percentages skipped are 1 - (total_method_rows / {fresh_rows_total}). "
                f"Original solve ({original_solve_total_calls} calls across {trials} problems) "
                "is excluded from per-edit call counts and reported separately."
            ),
            "cache_creation_included_in_per_edit_counts": False,
        },
        "model": {
            "architecture": "Linear(3, 32) -> ReLU -> Linear(32, 20)",
            "trainable_parameters": count_trainable_parameters(solver.model),
            "expected_parameters": EXPECTED_PARAMETER_COUNT,
            "checkpoint_sha256": solver.model_sha256,
            "checkpoint_origin": checkpoint_origin,
            "checkpoint_fallback_note": checkpoint_fallback_note,
            "single_column_eval": model_eval,
        },
        "methods": {
            METHOD_FRESH: {
                "label": "Fresh solve",
                "execution_mode": "measured_execution",
                "intentionally_unsafe": False,
                "exact_whole_answer_correct": fresh_correct,
                "denominator": trials,
                "errors": trials - fresh_correct,
                "agrees_with_fresh": fresh_correct,
                "trace_exact_matches": None,
                "hidden_within_tol": None,
                "logits_within_tol": None,
                "total_model_calls": fresh_calls_total,
                "total_evaluated_rows": fresh_rows_total,
                "calls_per_edit": round(fresh_calls_total / trials, 6),
                "fraction_skipped_vs_fresh": round(_fraction_skipped(fresh_rows_total), 6),
                "percent_skipped_vs_fresh": round(100.0 * _fraction_skipped(fresh_rows_total), 2),
            },
            METHOD_EDITED_ONLY: {
                "label": "Edited column only (unsafe)",
                "execution_mode": "measured_execution",
                "intentionally_unsafe": True,
                "exact_whole_answer_correct": naive_correct,
                "denominator": trials,
                "errors": trials - naive_correct,
                "agrees_with_fresh": naive_agrees_fresh,
                "trace_exact_matches": None,
                "hidden_within_tol": None,
                "logits_within_tol": None,
                "total_model_calls": naive_calls_total,
                "total_evaluated_rows": naive_rows_total,
                "calls_per_edit": round(naive_calls_total / trials, 6),
                "fraction_skipped_vs_fresh": round(_fraction_skipped(naive_rows_total), 6),
                "percent_skipped_vs_fresh": round(100.0 * _fraction_skipped(naive_rows_total), 2),
            },
            METHOD_EXACT_REPLAY: {
                "label": "Exact replay",
                "execution_mode": "measured_execution",
                "intentionally_unsafe": False,
                "exact_whole_answer_correct": replay_correct,
                "denominator": trials,
                "errors": trials - replay_correct,
                "agrees_with_fresh": replay_agrees_fresh,
                "trace_exact_matches": replay_trace_exact,
                "hidden_within_tol": replay_hidden_ok,
                "logits_within_tol": replay_logits_ok,
                "max_abs_hidden_diff": max_hidden_diff_overall,
                "max_abs_logit_diff": max_logit_diff_overall,
                "total_model_calls": replay_calls_total,
                "total_evaluated_rows": replay_rows_total,
                "calls_per_edit": round(replay_calls_total / trials, 6),
                "fraction_skipped_vs_fresh": round(_fraction_skipped(replay_rows_total), 6),
                "percent_skipped_vs_fresh": round(100.0 * _fraction_skipped(replay_rows_total), 2),
            },
        },
        "verification": {
            "original_solve_total_calls_excluded": original_solve_total_calls,
            "call_counter_matches_run_decisions": call_counter_ok,
            "denominator": trials,
            "first_mismatch": first_failure_overall,
            "all_exact_replay_checks_passed": (
                replay_correct == trials
                and replay_agrees_fresh == trials
                and replay_trace_exact == trials
                and replay_hidden_ok == trials
                and replay_logits_ok == trials
                and call_counter_ok == trials
                and fresh_correct == trials
            ),
        },
        "replay_call_distribution": histogram_sorted,
        "random_worst_case": {
            "edit_index": worst_case_index,
            "a": worst_case_comp.edit.original_a,
            "b": worst_case_comp.edit.original_b,
            "new_a": worst_case_comp.edit.new_a,
            "new_b": worst_case_comp.edit.new_b,
            "edit_from_right": worst_case_comp.edit.column_from_right,
            "replay_calls": worst_case_calls,
            "fresh_calls": width,
            "edited_only_answer": worst_case_comp.edited_only.answer_int,
            "replay_answer": worst_case_comp.replay.answer_int,
        },
        "cache_size_per_problem": {
            "width": width,
            "scope_note": "Single immutable width-16 original SolveCache (hidden[32] + logits[20] + column metadata).",
            "canonical_json_bytes_with_vectors_mean": round(statistics.fmean(cache_sizes_json), 1),
            "canonical_json_bytes_with_vectors_max": max(cache_sizes_json),
            "raw_float32_int32_payload_bytes": cache_sizes_raw[0],
            "python_container_shallow_bytes_mean": round(statistics.fmean(cache_sizes_py), 1),
        },
        "showcase_summary": [
            {
                "id": case["id"],
                "title": case["title"],
                "original": f"{case['original_a']} + {case['original_b']} = {case['original_answer_int']}",
                "edited": f"{case['new_a']} + {case['new_b']}",
                "naive_answer": case["edited_only"]["answer_int"],
                "naive_correct": case["edited_only"]["correct"],
                "replay_answer": case["replay"]["answer_int"],
                "fresh_answer": case["fresh"]["answer_int"],
                "replay_calls": case["replay"]["calls"],
                "fresh_calls": case["fresh"]["calls"],
                "replay_trace_exact": case["replay"]["trace_exact_match"],
            }
            for case in showcase_cases
        ],
        "timing": timing_result,
        "historical_comparison": {
            "reference": HISTORICAL_REFERENCE,
            "matches_edit_counts": (
                trials == HISTORICAL_REFERENCE["trials"]
                and width == HISTORICAL_REFERENCE["width"]
                and seed == HISTORICAL_REFERENCE["seed"]
                and naive_correct == trials - HISTORICAL_REFERENCE["edited_only_wrong_answers"]
                and replay_calls_total == HISTORICAL_REFERENCE["exact_replay_total_calls"]
                and fresh_calls_total == HISTORICAL_REFERENCE["fresh_total_calls"]
                and replay_correct == HISTORICAL_REFERENCE["exact_replay_correct"]
            ),
            "methodology_differences": [
                "Edited-column-only baseline is now executed separately (1 real neural call/edit) rather than simulated from exact replay.",
                "Isolated monotonic timing with warm-up and rotated ordering is now measured separately.",
                "Tracked trainer evaluates post-update weights so logged metrics match the saved checkpoint state.",
            ],
        },
    }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "command": command_label,
        "git": git_meta,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": str(solver.device),
            "precision": "float32",
            "threads": torch.get_num_threads() if solver.device.type == "cpu" else None,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0)
            if solver.device.type == "cuda"
            else None,
        },
        "seed": seed,
        "sampling_protocol": SAMPLING_PROTOCOL,
        "edit_list_sha256": edit_list_sha256,
        "checkpoint_sha256": solver.model_sha256,
        "checkpoint_origin": checkpoint_origin,
        "checkpoint_fallback_note": checkpoint_fallback_note,
        "cache_creation_included_in_per_edit_counts": False,
        "denominator": trials,
        "fresh_total_rows": fresh_rows_total,
        "artifacts": {
            "manifest": "manifest.json",
            "summary": "summary.json",
            "edits_csv": "edits.csv",
            "example_traces": "example_traces.json",
        },
    }

    example_traces = {
        "schema_version": 1,
        "checkpoint_sha256": solver.model_sha256,
        "device": str(solver.device),
        "cases": showcase_cases + [worst_case_serialized],
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "example_traces.json").write_text(
        json.dumps(example_traces, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "summary": summary,
        "manifest": manifest,
        "example_traces": example_traces,
        "csv_path": csv_path,
        "output_dir": out_dir,
    }
