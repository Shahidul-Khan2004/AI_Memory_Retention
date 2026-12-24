"""Acceptance tests for the deterministic addition replay baseline."""

from __future__ import annotations

import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.addition_replay.benchmark import (
    DEFAULT_SEED,
    DEFAULT_TRIALS,
    DEFAULT_WIDTH,
    generate_random_edits,
    hash_edit_list,
    run_benchmark,
)
from experiments.addition_replay.data import build_dataset, verify_dataset
from experiments.addition_replay.demo import main as demo_main
from experiments.addition_replay.model import (
    EXPECTED_PARAMETER_COUNT,
    AdditionColumnNet,
    count_trainable_parameters,
    load_model,
    verify_model_on_dataset,
)
from experiments.addition_replay.replay import (
    ColumnModelWrapper,
    build_original_cache,
    run_edit_comparison,
    solve_edited_column_only,
    solve_exact_replay,
    solve_fresh,
    validate_operands,
    validate_single_digit_edit,
)
from experiments.addition_replay.report import build_html_report
from experiments.addition_replay.train import TrainConfig, train_model


class TestDatasetAndModel(unittest.TestCase):
    def test_dataset_coverage_uniqueness_and_dtypes(self) -> None:
        inputs, targets = build_dataset()
        self.assertEqual(tuple(inputs.shape), (200, 3))
        self.assertEqual(tuple(targets.shape), (200,))
        self.assertEqual(inputs.dtype, torch.float32)
        self.assertEqual(targets.dtype, torch.long)
        self.assertEqual(int(targets.min().item()), 0)
        self.assertEqual(int(targets.max().item()), 19)
        seen = {(int(r[0]), int(r[1]), int(r[2])) for r in inputs.tolist()}
        self.assertEqual(len(seen), 200)

    def test_dataset_verification_rejects_corruption(self) -> None:
        inputs, targets = build_dataset()
        bad_targets = targets.clone()
        bad_targets[0] = 5
        with self.assertRaises(ValueError):
            verify_dataset(inputs, bad_targets)

        dup_inputs = inputs.clone()
        dup_inputs[1] = dup_inputs[0]
        with self.assertRaises(ValueError):
            verify_dataset(dup_inputs, targets)

    def test_model_architecture_and_parameter_count(self) -> None:
        model = AdditionColumnNet()
        self.assertEqual(count_trainable_parameters(model), EXPECTED_PARAMETER_COUNT)
        self.assertEqual(EXPECTED_PARAMETER_COUNT, 788)
        x = torch.zeros((4, 3), dtype=torch.float32)
        logits, hidden = model(x)
        self.assertEqual(tuple(logits.shape), (4, 20))
        self.assertEqual(tuple(hidden.shape), (4, 32))
        self.assertTrue((hidden >= 0).all().item())


class TestValidationAndTraining(unittest.TestCase):
    def test_edit_and_operand_validation(self) -> None:
        self.assertEqual(validate_operands("009", "010"), 3)
        with self.assertRaises(ValueError):
            validate_operands("", "")
        with self.assertRaises(ValueError):
            validate_operands("12", "123")
        with self.assertRaises(ValueError):
            validate_operands("12a", "123")
        # Reject non-ASCII Unicode digits.
        with self.assertRaises(ValueError):
            validate_operands("٣", "1")
        # Reject multi-digit edits and two-operand edits.
        with self.assertRaises(ValueError):
            validate_single_digit_edit("128", "244", "139", "244")
        with self.assertRaises(ValueError):
            validate_single_digit_edit("128", "244", "125", "245")
        # Reject no-op unless explicitly allowed.
        with self.assertRaises(ValueError):
            validate_single_digit_edit("128", "244", "128", "244", allow_noop=False)
        noop = validate_single_digit_edit("128", "244", "128", "244", allow_noop=True)
        self.assertTrue(noop.is_noop)

    def test_load_model_rejects_bad_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.pt"
            torch.save({"wrong_key": torch.zeros(1)}, bad_path)
            with self.assertRaises(ValueError):
                load_model(bad_path, device="cpu")


class TestReplayWithTrainedModel(unittest.TestCase):
    """Train one clean CPU model per class (fast: ~1 second) and verify everything."""

    tmp_dir: tempfile.TemporaryDirectory[str]
    train_dir: Path
    model: AdditionColumnNet
    model_sha256: str
    train_summary: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.train_dir = Path(cls.tmp_dir.name) / "training"
        cls.train_summary = train_model(
            output_dir=cls.train_dir,
            config=TrainConfig(seed=42, learning_rate=0.01, max_epochs=5000, early_stop_patience=50, device="cpu"),
            verbose=False,
        )
        cls.model, cls.model_sha256 = load_model(cls.train_dir / "best_model.pt", device="cpu", freeze=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()

    def _make_solver(self) -> ColumnModelWrapper:
        return ColumnModelWrapper(self.model, self.model_sha256, device="cpu")

    def test_training_reload_matches_logged_post_update_metrics(self) -> None:
        reloaded = self.train_summary["reloaded_cpu_evaluation"]
        self.assertTrue(reloaded["passed"])
        self.assertEqual(reloaded["correct"], 200)
        self.assertEqual(reloaded["total"], 200)
        self.assertAlmostEqual(
            reloaded["loss"],
            self.train_summary["best_checkpoint"]["logged_post_update_loss"],
            places=5,
        )
        # Ensure frozen weights after load_model.
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))
        eval_again = verify_model_on_dataset(self.model, device="cpu")
        self.assertEqual(eval_again["correct"], 200)

    def test_required_showcase_and_edge_cases(self) -> None:
        solver = self._make_solver()
        cases = [
            # (a, b, new_a, new_b, allow_noop, expected_orig, expected_naive, expected_new, expected_replay_calls)
            ("128", "244", "127", "244", False, 372, 371, 371, 1),
            ("128", "244", "125", "244", False, 372, 379, 369, 2),
            ("0999", "0000", "0999", "0001", False, 999, 990, 1000, 4),
            # 16 nines + 0 -> + 1 and reverse
            ("9999999999999999", "0000000000000000", "9999999999999999", "0000000000000001", False, 9999999999999999, 9999999999999990, 10000000000000000, 16),
            ("9999999999999999", "0000000000000001", "9999999999999999", "0000000000000000", False, 10000000000000000, 10000000000000009, 9999999999999999, 16),
            # Sandbox stress pair (999...98 + 1 <-> 999...99 + 1)
            ("9999999999999998", "0000000000000001", "9999999999999999", "0000000000000001", False, 9999999999999999, 9999999999999990, 10000000000000000, 16),
            ("9999999999999999", "0000000000000001", "9999999999999998", "0000000000000001", False, 10000000000000000, 10000000000000009, 9999999999999999, 16),
            # MSB edit: final carry changes 0 -> 1, naive updates final carry for MSB edit
            ("128", "244", "928", "244", False, 372, 1172, 1172, 1),
            # Leading-zero preservation and ripple into tens
            ("0012", "0034", "0019", "0034", False, 46, 43, 53, 2),
            # Edit to operand B
            ("128", "244", "128", "241", False, 372, 379, 369, 2),
            # Unchanged input (no-op) -> 0 calls
            ("128", "244", "128", "244", True, 372, 372, 372, 0),
        ]
        for a, b, na, nb, allow_noop, exp_orig, exp_naive, exp_new, exp_calls in cases:
            with self.subTest(case=f"{a}+{b}->{na}+{nb}"):
                comp = run_edit_comparison(solver, a, b, na, nb, allow_noop=allow_noop)
                self.assertEqual(comp.original_cache.answer_int, exp_orig)
                self.assertEqual(comp.edited_only.answer_int, exp_naive)
                self.assertEqual(comp.fresh.answer_int, exp_new)
                self.assertEqual(comp.replay.answer_int, exp_new)
                self.assertEqual(comp.replay.model_calls, exp_calls)
                self.assertEqual(comp.replay.evaluated_rows, exp_calls)
                self.assertEqual(comp.fresh.model_calls, len(a))
                self.assertEqual(comp.edited_only.model_calls, 0 if allow_noop and a == na and b == nb else 1)
                self.assertTrue(comp.audit.replay_correct)
                self.assertTrue(comp.audit.replay_trace_exact_match)
                self.assertTrue(comp.audit.replay_hidden_within_tol)
                self.assertTrue(comp.audit.replay_logits_within_tol)
                self.assertTrue(comp.audit.call_count_matches_run_decisions)
                self.assertIsNone(comp.audit.first_mismatch)
                # Leading zeros preserved in digit strings.
                self.assertEqual(len(comp.replay.answer_digits), len(a))
                if a == "0012" and na == "0019":
                    self.assertEqual(comp.replay.answer_digits, "0053")
                    self.assertEqual(comp.replay.final_carry, 0)
                if a == "0999" and nb == "0001":
                    self.assertEqual(comp.replay.answer_digits, "1000")
                    self.assertEqual(comp.replay.final_carry, 0)
                    self.assertEqual(comp.replay.answer_full, "1000")
                if na == "9999999999999999" and nb == "0000000000000001":
                    self.assertEqual(comp.replay.answer_digits, "0000000000000000")
                    self.assertEqual(comp.replay.final_carry, 1)
                    self.assertEqual(comp.replay.answer_full, "10000000000000000")

    def test_independent_forward_hook_proves_reused_columns_skip_model(self) -> None:
        observed_inputs: list[tuple[int, int, int]] = []

        def spy_hook(_module, args):
            x = args[0]
            self.assertEqual(int(x.shape[0]), 1)
            observed_inputs.append(tuple(int(v) for v in x[0].tolist()))

        handle = self.model.register_forward_pre_hook(spy_hook)
        try:
            solver = self._make_solver()
            cache, orig_calls, _ = build_original_cache(solver, "128", "244")
            self.assertEqual(orig_calls, 3)
            self.assertEqual(len(observed_inputs), 3)

            # Clear hook log before replay; original solve must not inflate replay count.
            observed_inputs.clear()
            solver.reset_counters()
            rep_127 = solve_exact_replay(solver, cache, "127", "244")
            self.assertEqual(rep_127.model_calls, 1)
            self.assertEqual(rep_127.evaluated_rows, 1)
            self.assertEqual(observed_inputs, [(7, 4, 0)])
            self.assertEqual(rep_127.decisions, ("RUN", "REUSE", "REUSE"))

            observed_inputs.clear()
            solver.reset_counters()
            rep_125 = solve_exact_replay(solver, cache, "125", "244")
            self.assertEqual(rep_125.model_calls, 2)
            self.assertEqual(observed_inputs, [(5, 4, 0), (2, 4, 0)])
            self.assertEqual(rep_125.decisions, ("RUN", "RUN", "REUSE"))

            observed_inputs.clear()
            solver.reset_counters()
            rep_noop = solve_exact_replay(solver, cache, "128", "244")
            self.assertEqual(rep_noop.model_calls, 0)
            self.assertEqual(observed_inputs, [])

            # Audit / fresh verification must not inflate replay result counters.
            fresh_res = solve_fresh(solver, "125", "244")
            self.assertEqual(fresh_res.model_calls, 3)
            self.assertEqual(rep_125.model_calls, 2)
        finally:
            handle.remove()

    def test_cache_immutability_and_invalidation(self) -> None:
        solver = self._make_solver()
        cache, _, _ = build_original_cache(solver, "128", "244")
        orig_snapshot = (cache.answer_int, cache.columns[0].inputs, cache.columns[0].hidden)

        with self.assertRaises(Exception):
            cache.final_carry = 1  # type: ignore[misc]
        with self.assertRaises(TypeError):
            cache.columns[0] = cache.columns[1]  # type: ignore[index]
        with self.assertRaises(TypeError):
            cache.columns[0].hidden[0] = 999.0  # type: ignore[index]

        # Running naive and replay must never alter the starting cache.
        solve_edited_column_only(solver, cache, "125", "244")
        solve_exact_replay(solver, cache, "125", "244")
        self.assertEqual(
            (cache.answer_int, cache.columns[0].inputs, cache.columns[0].hidden),
            orig_snapshot,
        )

        # Checkpoint SHA-256 mismatch invalidates cache.
        other_solver = ColumnModelWrapper(self.model, "0" * 64, device="cpu")
        with self.assertRaises(ValueError):
            solve_exact_replay(other_solver, cache, "125", "244")
        with self.assertRaises(ValueError):
            solve_edited_column_only(other_solver, cache, "125", "244")

        # Width mismatch invalidates cache.
        with self.assertRaises(ValueError):
            solve_exact_replay(solver, cache, "0125", "0244")

    def test_rng_protocol_determinism_and_benchmark_csv_consistency(self) -> None:
        edits = generate_random_edits(width=DEFAULT_WIDTH, trials=DEFAULT_TRIALS, seed=DEFAULT_SEED)
        self.assertEqual(len(edits), 1000)
        self.assertEqual(
            edits[0],
            ("2005563494988189", "4411576839328343", "2005763494988189", "4411576839328343"),
        )
        self.assertEqual(hash_edit_list(edits), hash_edit_list(generate_random_edits()))

        run_dir = Path(self.tmp_dir.name) / "bench_test"
        solver = self._make_solver()
        out = run_benchmark(
            solver,
            run_dir,
            width=16,
            trials=50,
            seed=42,
            checkpoint_origin="unit_test",
            measure_timing=True,
            warmup_edits=5,
            timing_repeats=2,
        )
        summary = out["summary"]
        self.assertTrue(summary["verification"]["all_exact_replay_checks_passed"])

        # Recompute totals from CSV and verify exact agreement with summary.json.
        with out["csv_path"].open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(int(r["replay_calls"]) for r in rows), summary["methods"]["exact_replay"]["total_model_calls"])
        self.assertEqual(sum(int(r["fresh_calls"]) for r in rows), summary["methods"]["fresh"]["total_model_calls"])
        self.assertEqual(sum(int(r["edit_only_calls"]) for r in rows), summary["methods"]["edited_column_only"]["total_model_calls"])
        self.assertEqual(sum(int(r["edit_only_correct"]) for r in rows), summary["methods"]["edited_column_only"]["exact_whole_answer_correct"])
        self.assertEqual(sum(int(r["replay_correct"]) for r in rows), summary["methods"]["exact_replay"]["exact_whole_answer_correct"])

        # Build offline HTML report and verify no remote assets, no private paths, real embedded data.
        html_path = build_html_report(
            summary=summary,
            manifest=out["manifest"],
            example_traces=out["example_traces"],
            output_path=run_dir / "report.html",
        )
        text = html_path.read_text(encoding="utf-8")
        urls = set(re.findall(r"https?://[^\s\"'<>)]+", text))
        self.assertLessEqual(urls, {"http://www.w3.org/2000/svg"})
        self.assertIn("REUSE", text)
        self.assertIn("RUN", text)
        self.assertIn("WRONG", text)
        self.assertNotIn(str(Path(self.tmp_dir.name)), text)

        m = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', text, re.S)
        self.assertIsNotNone(m)
        embedded = json.loads(m.group(1))
        self.assertEqual(embedded["summary"]["methods"]["exact_replay"]["total_model_calls"], summary["methods"]["exact_replay"]["total_model_calls"])
        self.assertGreaterEqual(len(embedded["example_traces"]["cases"]), 8)
        # Catch Python string-escaping mistakes inside the embedded JavaScript block.
        self.assertIn(r'Click \"Next column\" to step here.', text)
        self.assertIn(r'"Trace for \"" + c.title + "\"', text)

    def test_failed_supplied_checkpoint_falls_back_and_preserves_original(self) -> None:
        bad_ckpt = Path(self.tmp_dir.name) / "untrained_bad.pt"
        # Save an untrained random model that will fail 200/200.
        torch.manual_seed(99)
        bad_model = AdditionColumnNet()
        torch.save(bad_model.state_dict(), bad_ckpt)
        before_bytes = bad_ckpt.read_bytes()

        fb_train_dir = Path(self.tmp_dir.name) / "fb_train"
        fb_run_dir = Path(self.tmp_dir.name) / "fb_run"
        rc = demo_main(
            [
                "custom",
                "--checkpoint",
                str(bad_ckpt),
                "--training-dir",
                str(fb_train_dir),
                "--output-dir",
                str(fb_run_dir),
                "--trials",
                "10",
                "--no-timing",
                "--a",
                "128",
                "--b",
                "244",
                "--new-a",
                "125",
                "--new-b",
                "244",
            ]
        )
        self.assertEqual(rc, 0)
        # Original supplied checkpoint must be preserved byte-for-byte.
        self.assertEqual(bad_ckpt.read_bytes(), before_bytes)
        manifest = json.loads((fb_run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn("failed 200/200 gate", manifest["checkpoint_fallback_note"])
        self.assertEqual(manifest["environment"]["device"], "cpu")
        traces = json.loads((fb_run_dir / "example_traces.json").read_text(encoding="utf-8"))
        self.assertEqual(traces["cases"][0]["id"], "custom_edit")


if __name__ == "__main__":
    unittest.main()
