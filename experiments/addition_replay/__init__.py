"""Deterministic dependency-aware replay baseline for single-column neural addition."""

from .data import build_dataset, verify_dataset
from .model import (
    EXPECTED_PARAMETER_COUNT,
    AdditionColumnNet,
    count_trainable_parameters,
    load_model,
    sha256_file,
    verify_model_on_dataset,
)
from .replay import (
    AuditResult,
    ColumnModelWrapper,
    ColumnRecord,
    EditComparison,
    SolveCache,
    SolveResult,
    audit_edit_comparison,
    format_answer_display,
    format_digits,
    run_edit_comparison,
    solve_edited_column_only,
    solve_exact_replay,
    solve_fresh,
    validate_operands,
    validate_single_digit_edit,
)

__all__ = [
    "AdditionColumnNet",
    "AuditResult",
    "ColumnModelWrapper",
    "ColumnRecord",
    "EXPECTED_PARAMETER_COUNT",
    "EditComparison",
    "SolveCache",
    "SolveResult",
    "audit_edit_comparison",
    "build_dataset",
    "count_trainable_parameters",
    "format_answer_display",
    "format_digits",
    "load_model",
    "run_edit_comparison",
    "sha256_file",
    "solve_edited_column_only",
    "solve_exact_replay",
    "solve_fresh",
    "validate_operands",
    "validate_single_digit_edit",
    "verify_dataset",
    "verify_model_on_dataset",
]
