"""CLI entry point for the addition replay demo, training, benchmark, and custom edits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .benchmark import (
    DEFAULT_SEED,
    DEFAULT_TIMING_REPEATS,
    DEFAULT_TRIALS,
    DEFAULT_WARMUP_EDITS,
    DEFAULT_WIDTH,
    run_benchmark,
)
from .model import AdditionColumnNet, load_model, verify_model_on_dataset
from .replay import ColumnModelWrapper
from .report import build_html_report
from .train import (
    DEFAULT_OUTPUT_DIR as DEFAULT_TRAIN_DIR,
    EARLY_STOP_PATIENCE,
    LEARNING_RATE,
    MAX_EPOCHS,
    SEED as TRAIN_SEED,
    TrainConfig,
    resolve_device,
    train_model,
)

DEFAULT_RUN_DIR = Path(__file__).resolve().parent / "runs" / "latest"


def _origin_label(path: Path, source_kind: str) -> str:
    """Describe checkpoint provenance without leaking private absolute paths."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        rel = path.resolve().relative_to(repo_root)
        return f"{source_kind} ({rel})"
    except ValueError:
        return f"{source_kind} ({path.name})"


def prepare_model(
    *,
    checkpoint: Path | None,
    training_dir: Path,
    device: torch.device,
    retrain: bool = False,
    seed: int = TRAIN_SEED,
    lr: float = LEARNING_RATE,
    max_epochs: int = MAX_EPOCHS,
    patience: int = EARLY_STOP_PATIENCE,
) -> tuple[AdditionColumnNet, str, str, str | None]:
    """Load and verify a supplied/existing checkpoint, or train an independent CPU model."""
    fallback_note: str | None = None

    if checkpoint is not None and not retrain:
        try:
            model, digest = load_model(checkpoint, device=device, freeze=True)
            report = verify_model_on_dataset(model, device=device)
            if report["passed"]:
                origin = _origin_label(checkpoint, "supplied_local_checkpoint")
                print(
                    f"Loaded supplied checkpoint ({digest[:12]}...): "
                    f"{report['correct']}/{report['total']} on {device} "
                    f"(loss={report['loss']:.6f})"
                )
                return model, digest, origin, None
            fallback_note = (
                f"Supplied checkpoint {checkpoint.name} (sha256={digest[:12]}...) "
                f"failed 200/200 gate ({report['correct']}/{report['total']} correct, "
                f"loss={report['loss']:.6f}). Preserved original and trained a fresh model."
            )
            print(f"WARNING: {fallback_note}")
        except Exception as exc:
            fallback_note = (
                f"Supplied checkpoint {checkpoint.name} could not be loaded safely "
                f"({type(exc).__name__}: {exc}). Preserved original and trained a fresh model."
            )
            print(f"WARNING: {fallback_note}")

    default_best = training_dir / "best_model.pt"
    if not retrain and checkpoint is None and default_best.is_file():
        try:
            model, digest = load_model(default_best, device=device, freeze=True)
            report = verify_model_on_dataset(model, device=device)
            if report["passed"]:
                origin = _origin_label(default_best, "cached_tracked_training_checkpoint")
                print(
                    f"Reused verified training checkpoint ({digest[:12]}...): "
                    f"{report['correct']}/{report['total']} on {device} "
                    f"(loss={report['loss']:.6f})"
                )
                return model, digest, origin, None
            print(
                f"Existing training checkpoint scored {report['correct']}/{report['total']}; "
                "retraining."
            )
        except Exception as exc:
            print(f"Existing training checkpoint invalid ({exc}); retraining.")

    train_cfg = TrainConfig(
        seed=seed,
        learning_rate=lr,
        max_epochs=max_epochs,
        early_stop_patience=patience,
        device="cpu" if device.type == "cpu" else str(device),
    )
    train_summary = train_model(output_dir=training_dir, config=train_cfg, verbose=True)
    reloaded = train_summary["reloaded_cpu_evaluation"]
    if not reloaded["passed"]:
        diag_path = training_dir / "failure_diagnostics.json"
        diag_path.write_text(json.dumps(train_summary, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(
            f"Independent training failed the 200/200 gate "
            f"({reloaded['correct']}/{reloaded['total']}). "
            f"Diagnostics saved to {diag_path}."
        )

    best_path = training_dir / "best_model.pt"
    model, digest = load_model(best_path, device=device, freeze=True)
    eval_on_device = verify_model_on_dataset(model, device=device)
    if not eval_on_device["passed"]:
        raise RuntimeError(
            f"Reloaded checkpoint passed on CPU but scored "
            f"{eval_on_device['correct']}/{eval_on_device['total']} on {device}."
        )
    origin = _origin_label(best_path, "fresh_tracked_training")
    return model, digest, origin, fallback_note


def print_case_walkthrough(case: dict[str, Any]) -> None:
    """Print an accessible right-to-left walkthrough for a single recorded case."""
    print(
        f"\n[{case['title']}]  "
        f"{case['original_a']} + {case['original_b']} = {case['original_answer_int']}  ->  "
        f"{case['new_a']} + {case['new_b']} = {case['expected_int']}"
    )
    print(f"  {case['summary']}")
    print(
        f"  {'Col':>3}  {'Place':<9} {'Old triple':<11} {'New triple':<11} "
        f"{'Old':>3} {'New':>3}  {'Decision':<6}  {'Audit-only h diff':<18} Reason"
    )
    for step in case["steps"]:
        old_t = tuple(step["old_inputs"])
        new_t = tuple(step["new_inputs"])
        audit_str = f"{step['audit_only_hidden_changed']}/{step['audit_only_hidden_total']} (audit)"
        print(
            f"  {step['col']:>3}  {step['place']:<9} {str(old_t):<11} {str(new_t):<11} "
            f"{step['old_total']:>3} {step['new_total']:>3}  {step['decision']:<6}  "
            f"{audit_str:<18} {step['reason']}"
        )
    naive = case["edited_only"]
    replay = case["replay"]
    fresh = case["fresh"]
    naive_tag = "OK" if naive["correct"] else "WRONG"
    replay_tag = "EXACT" if replay["correct"] and replay["trace_exact_match"] else "MISMATCH"
    print(
        f"  Answers: Fresh={fresh['answer_int']} ({fresh['calls']}/{fresh['calls']} calls) | "
        f"Edited-only={naive['answer_int']} [{naive_tag}, unsafe] ({naive['calls']}/{fresh['calls']} calls) | "
        f"Exact-replay={replay['answer_int']} [{replay_tag}] ({replay['calls']}/{fresh['calls']} calls)"
    )


def print_summary_table(summary: dict[str, Any]) -> None:
    """Print the benchmark table and honest scope caveats."""
    proto = summary["protocol"]
    print(
        f"\n=== {proto['trials']} Random Single-Digit Edits "
        f"(width={proto['width']}, seed={proto['seed']}, edit_hash={proto['edit_list_sha256'][:12]}...) ==="
    )
    print(
        f"{'Method':<30} {'Exact':>11} {'Errors':>6} {'Calls/Rows':>12} "
        f"{'Calls/Edit':>10} {'Skipped':>9}"
    )
    print("-" * 84)
    for key in ("fresh", "edited_column_only", "exact_replay"):
        m = summary["methods"][key]
        print(
            f"{m['label']:<30} "
            f"{m['exact_whole_answer_correct']:>5}/{m['denominator']:<5} "
            f"{m['errors']:>6} "
            f"{m['total_model_calls']:>12} "
            f"{m['calls_per_edit']:>10.3f} "
            f"{m['percent_skipped_vs_fresh']:>8.2f}%"
        )
    print(
        f"Note: Original solve ({summary['verification']['original_solve_total_calls_excluded']} calls) "
        "is excluded from per-edit counts. All three methods used measured execution (1 row/call)."
    )
    print("Recomputed columns distribution:", summary["replay_call_distribution"])
    timing = summary["timing"]
    if timing["measured"]:
        print(
            f"\nIsolated timing ({timing['device']}, threads={timing['threads']}, "
            f"{timing['unique_edits']} edits x {timing['repeats']} repeats, "
            f"warmup={timing['warmup_edits']}):"
        )
        build = timing["one_time_original_solve_cache_creation"]
        print(
            f"  One-time cache build: median={build['median_us']:.2f} us, "
            f"p95={build['p95_us']:.2f} us (n={build['sample_count']})"
        )
        for key in ("fresh", "edited_column_only", "exact_replay"):
            t = timing["methods"][key]
            print(
                f"  {key:<20}: median={t['median_us']:.2f} us, "
                f"p95={t['p95_us']:.2f} us (n={t['sample_count']})"
            )
    else:
        print("\nTiming: timing not measured.")


def _execute_suite(
    args: argparse.Namespace,
    *,
    command_label: str,
    custom_case: tuple[str, str, str, str] | None = None,
) -> int:
    device = resolve_device(args.device)
    model, digest, origin, fallback_note = prepare_model(
        checkpoint=args.checkpoint,
        training_dir=args.training_dir,
        device=device,
        retrain=args.retrain,
    )
    solver = ColumnModelWrapper(model, digest, device=device)
    result = run_benchmark(
        solver,
        output_dir=args.output_dir,
        width=args.width,
        trials=args.trials,
        seed=args.seed,
        checkpoint_origin=origin,
        checkpoint_fallback_note=fallback_note,
        command_label=command_label,
        measure_timing=not args.no_timing,
        warmup_edits=args.warmup_edits,
        timing_repeats=args.timing_repeats,
        custom_case=custom_case,
    )

    if custom_case is not None:
        print_case_walkthrough(result["example_traces"]["cases"][0])
    else:
        for case in result["example_traces"]["cases"][:5]:
            print_case_walkthrough(case)

    print_summary_table(result["summary"])

    report_path = build_html_report(
        summary=result["summary"],
        manifest=result["manifest"],
        example_traces=result["example_traces"],
        output_path=args.output_dir / "report.html",
    )
    print(f"\nOffline HTML report: {report_path}")
    print(f"Artifacts saved in:  {result['output_dir']}")

    if args.summary_out is not None:
        summary_out = Path(args.summary_out)
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(
            json.dumps(result["summary"], indent=2) + "\n", encoding="utf-8"
        )
        print(f"Compact summary written to: {summary_out}")

    return 0 if result["summary"]["verification"]["all_exact_replay_checks_passed"] else 1


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit path to a trusted local state_dict checkpoint (.pt).",
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=DEFAULT_TRAIN_DIR,
        help="Directory where newly trained checkpoints and logs are stored (ignored).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Directory for manifest, summary, CSV, traces, and HTML report (ignored).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Train fresh weights instead of reusing a cached training checkpoint.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--warmup-edits", type=int, default=DEFAULT_WARMUP_EDITS)
    parser.add_argument("--timing-repeats", type=int, default=DEFAULT_TIMING_REPEATS)
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional path to also write the compact summary.json.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.addition_replay",
        description=(
            "Deterministic dependency-aware replay baseline for single-column "
            "neural addition. Run with no subcommand to prepare weights, run the "
            "demo + benchmark, and generate the offline HTML report."
        ),
    )
    _add_common_args(parser)
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Prepare weights, run demo + benchmark, build HTML.")
    _add_common_args(run_p)

    demo_p = sub.add_parser("demo", help="Run terminal demo, benchmark, and HTML report.")
    _add_common_args(demo_p)

    bench_p = sub.add_parser("benchmark", help="Run benchmark and generate artifacts + HTML.")
    _add_common_args(bench_p)

    train_p = sub.add_parser("train", help="Train AdditionColumnNet from scratch.")
    train_p.add_argument("--output-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    train_p.add_argument("--seed", type=int, default=TRAIN_SEED)
    train_p.add_argument("--lr", type=float, default=LEARNING_RATE)
    train_p.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    train_p.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    train_p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")

    custom_p = sub.add_parser(
        "custom", help="Run a custom fixed-width edit and regenerate the offline HTML report."
    )
    _add_common_args(custom_p)
    custom_p.add_argument("--a", required=True, help="Original operand A (fixed-width digits).")
    custom_p.add_argument("--b", required=True, help="Original operand B (fixed-width digits).")
    custom_p.add_argument("--new-a", required=True, help="Edited operand A.")
    custom_p.add_argument("--new-b", required=True, help="Edited operand B.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "run"

    if cmd == "train":
        cfg = TrainConfig(
            seed=args.seed,
            learning_rate=args.lr,
            max_epochs=args.max_epochs,
            early_stop_patience=args.patience,
            device=args.device,
        )
        summary = train_model(output_dir=args.output_dir, config=cfg, verbose=True)
        return 0 if summary["reloaded_cpu_evaluation"]["passed"] else 1

    if cmd == "custom":
        label = (
            f"python -m experiments.addition_replay custom "
            f"--a {args.a} --b {args.b} --new-a {args.new_a} --new-b {args.new_b}"
        )
        return _execute_suite(
            args,
            command_label=label,
            custom_case=(args.a, args.b, args.new_a, args.new_b),
        )

    label = f"python -m experiments.addition_replay {cmd} --width {args.width} --trials {args.trials} --seed {args.seed}"
    if args.checkpoint is not None:
        label += f" --checkpoint {args.checkpoint.name}"
    if args.retrain:
        label += " --retrain"
    return _execute_suite(args, command_label=label)


if __name__ == "__main__":
    raise SystemExit(main())
