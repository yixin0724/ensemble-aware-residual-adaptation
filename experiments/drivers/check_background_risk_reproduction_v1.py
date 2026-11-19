"""Check replay identity, frozen arithmetic, release order and execution limits.

These checks do not fit a model or read observation/forecast arrays. Temporary
fixtures are explicit synthetic control metadata, never scientific results.
"""
import argparse
import ast
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.execution import ExecutionBudget, ExecutionGuard
from runoff_response.io import ResourceGuard, read_json, source_record, timestamp, write_json
from runoff_response.paper_inputs import PaperInputs
from runoff_response.retained_fusion_inputs import RetainedFusionInputs
from background_risk_confirmation_inputs_v1 import BackgroundRiskConfirmationInputs
from background_risk_confirmation_study_v2 import BackgroundRiskStudy
import background_risk_confirmation_statistics_v2 as original_statistics
from background_risk_reproduction_inputs_v1 import BackgroundRiskReproductionInputs, ReproductionPaperInputs
from background_risk_reproduction_study_v1 import BackgroundRiskReproductionStudy
from background_risk_reproduction_resources_v1 import BUDGETS, memory_scope, resource_spec
import background_risk_reproduction_statistics_v1 as replay_statistics
import background_risk_reproduction_history_v1 as history
import reproduce_background_risk_v1 as runner


def resources():
    budget = ExecutionBudget(threads=1, inter_op_threads=1, planning_seconds=60,
        training_seconds=90, job_seconds=120, max_rss_gib=3, min_available_gib=2.5, min_disk_gib=20).as_dict()
    return dict(format="background_risk_reproduction_resources_v1", maximum_stage_index=9,
        memory_policy="observe_only", round_seconds=600, maximum_artifact_bytes=2**30,
        estimated_scope_seconds=120, execution_admitted=True, execution_basis="synthetic control test",
        measured_environment=dict(synthetic=True), sources=[], **{k: deepcopy(budget) for k in BUDGETS})


def numeric_driver(module):
    tree = ast.parse(Path(module.__file__).read_text())
    analyze = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "analyze")
    body = next(n for n in ast.walk(analyze) if isinstance(n, ast.With)
        and ast.unparse(n.items[0].context_expr) == "threadpool_limits(limits=1)").body
    result = []
    for node in body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "sources":
            break
        if isinstance(node, ast.If) and ast.unparse(node.test) == "rehearsal_replicates is not None":
            continue
        result.append(ast.dump(node, include_attributes=False))
    return result


class ReplayChecks(unittest.TestCase):
    original = None
    temporary_parent = None

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic-control-", dir=self.temporary_parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.resource = resources()
        write_json(self.root / "resources.json", self.resource)
        self.job = dict(kind="inputs", action="raw", receipt="inputs/actions/raw-complete.json", recoverable=False)
        self.plan = dict(format=runner.FORMAT, role=runner.ROLE, independent_confirmation=False,
            resources=source_record(self.root / "resources.json", self.root), output="programme", input_output="inputs",
            input_configuration=dict(path="input.json", sha256="synthetic-input"), jobs=[self.job])
        write_json(self.root / "plan.json", self.plan)
        self.plan_path = self.root / "plan.json"

    def start(self, *, ago=0):
        write_json(self.root / "programme/execution/started.json", dict(
            created_utc=(datetime.now(timezone.utc)-timedelta(seconds=ago)).isoformat(),
            plan=source_record(self.plan_path, self.root)))

    def completion(self, *, role=runner.ROLE, independent=False):
        write_json(self.root / self.job["receipt"], dict(status="completed", role=role,
            independent_confirmation=independent, input_configuration_sha256="synthetic-input", outputs=[], sources=[]))

    def test_all_numeric_study_methods_are_inherited(self):
        names = [name for name, value in BackgroundRiskStudy.__dict__.items()
                 if callable(value) and name not in ("__init__", "_finish", "require_later")]
        self.assertGreaterEqual(len(names), 20)
        for name in names:
            self.assertIs(getattr(BackgroundRiskStudy, name), getattr(BackgroundRiskReproductionStudy, name), name)

    def test_all_numeric_input_actions_are_inherited(self):
        for name in ("run", "history", "supplement", "fit_scales", "grid", "bundle"):
            self.assertIs(getattr(BackgroundRiskReproductionInputs, name), getattr(RetainedFusionInputs, name), name)
        self.assertIs(BackgroundRiskReproductionInputs.require_later, BackgroundRiskConfirmationInputs.require_later)
        for name in ("prepare_raw", "prepare_training", "panel", "weather"):
            self.assertIs(getattr(ReproductionPaperInputs, name), getattr(PaperInputs, name), name)

    def test_full_statistical_arithmetic_and_kernels_unchanged(self):
        self.assertEqual(numeric_driver(original_statistics), numeric_driver(replay_statistics))
        for name in ("full_basin_errors", "spatial_sensitivities", "year_contributions", "bootstrap",
                     "compare", "score_predictions", "aggregate"):
            self.assertIs(getattr(replay_statistics, name), getattr(original_statistics, name), name)
        self.assertIs(replay_statistics.STATISTICAL_CONTRACT, original_statistics.STATISTICAL_CONTRACT)

    def test_complete_245_stage_graph_matches_original(self):
        design = read_json(self.original / "locks/scientific-design-v1.json")
        configured = read_json(self.original / "results/confirmation-v1/programme/configuration/report.json")
        original_job = configured["jobs"][0]
        inputs = original_job["receipt"].split("/actions/")[0]
        output = configured["configurations"]["mixed"].split("/configuration/")[0]
        jobs = runner.build_jobs(design["base_scientific"], inputs, output)
        self.assertEqual(jobs, configured["jobs"])
        schedule = runner.validate_jobs(jobs, design["base_scientific"]["seeds"])
        self.assertEqual(schedule["total_stages"], 245)
        self.assertEqual(schedule["common_seal_index"], 188)
        self.assertEqual(design["statistics"], original_statistics.STATISTICAL_CONTRACT)

    def test_observation_only_retains_time_and_disk_checks(self):
        old = ResourceGuard.check
        tiny = ExecutionBudget(threads=1, planning_seconds=60, training_seconds=90, job_seconds=120,
            max_rss_gib=1e-9, min_available_gib=1000000, min_disk_gib=20)
        with memory_scope("observe_only"):
            guard = ExecutionGuard(tiny, self.root)
            try:
                self.assertEqual(guard.check()["memory_policy"], "observe_only")
                guard.start -= 121
                with self.assertRaises(RuntimeError):
                    guard.check()
                guard.start += 121
                guard.minimum_disk = 19 * 2**30
                with self.assertRaisesRegex(RuntimeError, "Disk headroom"):
                    guard.check()
            finally:
                guard.close()
        self.assertIs(ResourceGuard.check, old)

    def test_memory_scope_restores_after_nested_failure(self):
        old = ResourceGuard.check
        with self.assertRaisesRegex(ValueError, "intentional"):
            with memory_scope("observe_only"):
                first = ResourceGuard.check
                with memory_scope("observe_only"):
                    self.assertIsNot(ResourceGuard.check, first)
                self.assertIs(ResourceGuard.check, first)
                raise ValueError("intentional")
        self.assertIs(ResourceGuard.check, old)
        with memory_scope("enforce"):
            self.assertIs(ResourceGuard.check, old)

    def test_history_cli_passes_same_numeric_arguments_under_policy(self):
        old = ResourceGuard.check
        seen = []
        def numeric(*args):
            self.assertIsNot(ResourceGuard.check, old)
            seen.append(args)
        argv = ["history", "--panel", "panel.npz", "--site", "00000001", "--horizon", "3",
                "--output", "history-output", "--expected-panel-sha256", "identity", "--memory-policy", "observe_only"]
        with patch.object(sys, "argv", argv), patch.object(history, "rebuild", numeric):
            history.main()
        self.assertEqual(seen, [("panel.npz", "00000001", 3, "history-output", "identity")])
        self.assertIs(ResourceGuard.check, old)

    def test_resource_admission_rejects_undeclared_scope(self):
        for field, value in (("execution_admitted", False), ("maximum_stage_index", 246),
                             ("estimated_scope_seconds", 600), ("memory_policy", "skip_everything")):
            item = deepcopy(self.resource); item[field] = value
            with self.assertRaises((ValueError, RuntimeError), msg=field):
                resource_spec(item, require_admission=True)
        item = deepcopy(self.resource); item["neural_budget"]["min_disk_gib"] = 1
        with self.assertRaises(ValueError):
            resource_spec(item)

    def test_worker_rejects_stage_outside_nine_stage_scope(self):
        self.start()
        for index in (0, 10, True):
            with self.assertRaises(ValueError):
                runner.verify_worker_scope(self.root, self.plan_path, self.plan, index)

    def test_worker_does_not_reset_expired_clock(self):
        self.start(ago=601)
        with self.assertRaises(TimeoutError):
            runner.verify_worker_scope(self.root, self.plan_path, self.plan, 1)

    def test_worker_cannot_skip_previous_stage(self):
        self.start()
        with self.assertRaises(FileNotFoundError):
            runner.verify_worker_scope(self.root, self.plan_path, self.plan, 2)

    def test_worker_checks_previous_receipt_identity(self):
        self.start(); self.completion()
        receipt = source_record(self.root / self.job["receipt"], self.root)
        value = dict(index=1, plan=source_record(self.plan_path, self.root), job=self.job, receipt=receipt)
        stage = self.root / "programme/execution/stages/001.json"
        write_json(stage, value)
        self.assertEqual(runner.verify_worker_scope(self.root, self.plan_path, self.plan, 2), self.resource)
        value["receipt"]["sha256"] = "changed"
        write_json(stage, value, replace=True)
        with self.assertRaises(ValueError):
            runner.verify_worker_scope(self.root, self.plan_path, self.plan, 2)

    def test_old_confirmation_receipt_is_rejected(self):
        self.completion(role="reserved_basin_confirmation", independent=True)
        with self.assertRaisesRegex(ValueError, "another replay"):
            runner.completed(self.root, self.plan, self.job)

    def test_false_independence_flag_is_required(self):
        self.completion(independent=True)
        with self.assertRaisesRegex(ValueError, "another replay"):
            runner.completed(self.root, self.plan, self.job)

    def test_changed_sources_are_rejected_before_execution(self):
        code = self.root / "code.py"; code.write_text("x = 1\n")
        self.plan.update(sources=[source_record(code, self.root)], code_sources=[source_record(code, self.root)])
        write_json(self.plan_path, self.plan, replace=True)
        code.write_text("x = 2\n")
        with patch.object(runner, "code_sources", return_value=[code]), self.assertRaisesRegex(ValueError, "Source changed"):
            runner.load_plan(self.root, "plan.json")

    def test_new_source_file_is_rejected_before_execution(self):
        first = self.root / "a.py"; first.write_text("x = 1\n")
        second = self.root / "b.py"; second.write_text("x = 2\n")
        self.plan.update(sources=[source_record(first, self.root)], code_sources=[source_record(first, self.root)])
        write_json(self.plan_path, self.plan, replace=True)
        with patch.object(runner, "code_sources", return_value=[first, second]), self.assertRaisesRegex(ValueError, "source-file set"):
            runner.load_plan(self.root, "plan.json")

    def test_termination_targets_only_owned_process_group(self):
        process = SimpleNamespace(pid=987654, wait=lambda timeout: 0, poll=lambda: 0)
        with patch("reproduce_retained_fusion_v1.os.killpg") as kill:
            result = runner.terminate_stage(process)
        self.assertEqual([call.args for call in kill.call_args_list],
                         [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)])
        self.assertEqual(result["process_group"], process.pid)

    def test_executor_rejects_untracked_completion_without_launching(self):
        write_json(self.root / "settings.json", dict(execution=self.resource["neural_budget"]))
        write_json(self.root / "input.json", dict(input_settings=dict(path="settings.json")))
        self.completion()
        with patch.object(runner, "load_plan", return_value=(self.root, self.plan_path, self.plan)), \
             patch.object(runner.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(ValueError, "untracked numerical receipt"):
                runner.execute(self.root, "plan.json")
        launch.assert_not_called()
        self.assertTrue((self.root / self.job["receipt"]).exists())

    def test_executor_resume_preserves_original_clock(self):
        self.start(ago=601)
        original = (self.root / "programme/execution/started.json").read_bytes()
        write_json(self.root / "settings.json", dict(execution=self.resource["neural_budget"]))
        write_json(self.root / "input.json", dict(input_settings=dict(path="settings.json")))
        with patch.object(runner, "load_plan", return_value=(self.root, self.plan_path, self.plan)), \
             patch.object(runner.subprocess, "Popen") as launch:
            with self.assertRaises(TimeoutError):
                runner.execute(self.root, "plan.json", resume=True)
        launch.assert_not_called()
        self.assertEqual((self.root / "programme/execution/started.json").read_bytes(), original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-study", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=False)
    ReplayChecks.original, ReplayChecks.temporary_parent = Path(args.original_study).resolve(), out
    stream = io.StringIO(); started = time.monotonic()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ReplayChecks))
    (out / "checks.txt").write_text(stream.getvalue())
    files = [Path(__file__)] + [CODE / "research" / (name+".py") for name in (
        "background_risk_reproduction_resources_v1", "background_risk_reproduction_history_v1",
        "background_risk_reproduction_inputs_v1", "background_risk_reproduction_study_v1",
        "background_risk_reproduction_statistics_v1", "configure_background_risk_reproduction_v1",
        "reproduce_background_risk_v1")]
    report = dict(status="passed" if result.wasSuccessful() else "failed", created_utc=timestamp(),
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), seconds=time.monotonic()-started,
        source_files=[source_record(p, CODE) for p in files], new_training=False, numerical_forecasts_read=False,
        scope="Control/identity tests and exact source arithmetic checks; not an executed full reproduction")
    write_json(out / "report.json", report)
    print(stream.getvalue()); print({k:report[k] for k in ("status", "tests", "failures", "errors", "seconds")})
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
