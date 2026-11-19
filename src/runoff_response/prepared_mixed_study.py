"""Phase-separated study execution for explicit residual and direct-Q families.

Each fitting/selection/refitting job can run in a fresh process. A common seal
requires every declared family, member and repeat before later data may be
opened. Scientific scope, data reconstruction and resource admission remain
the caller's responsibility; an execution receipt is not independent evidence.
"""
from copy import deepcopy
import gc
from pathlib import Path
import re
import time

import numpy as np
import torch

from .execution import ExecutionBudget, ExecutionGuard, set_threads
from .forecast_state_aggregation import ForecastStateSpec
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json
from .occurrence_adaptation import AdaptationSpec
from .prepared_direct_q_runtime import PreparedDirectQRuntime
from .prepared_feedback_runtime import (STAGES, aggregate_mature_stages, prepare_feedback_cache, run_mature_stages)
from .prepared_input_bundle import PreparedInputBundle
from .prepared_point_program import (compose_points, freeze_program, mature_score_mask,
    require_program_available, select_by_lead, validate_program)
from .prepared_residual_runtime import PreparedResidualRuntime, joint_basin_score
from .scaled_nonlinear_readout import ScaledNonlinearSpec


FORMAT = "runoff_response_prepared_mixed_study_v1"
IDENTITY = ("issue", "target_date", "site_index")


def _path(root, relative):
    value = Path(relative)
    path = (root / value).resolve()
    if value.is_absolute() or not path.is_relative_to(root):
        raise ValueError("Paths must be relative to the declared study root")
    return path


def _name(value):
    if not isinstance(value, str) or value in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError("Use nonempty portable stage/family/recipe names")
    return value


def member_name(family, seed, state="S"):
    return f"{family}_s{seed}_{state}"


def validate_plan(plan):
    required = {"format", "role", "early_bundle", "sources", "families", "seeds",
        "weight_decay", "subset_indices", "adaptations", "calibration", "state_rules",
        "selection_calendar", "evaluation_calendar", "later_calendar", "minimum_per_basin",
        "composition", "menus", "refit_repeats", "budget", "round_seconds", "external_early_gates"}
    if set(plan) != required or plan["format"] != FORMAT:
        raise ValueError("Declare exactly the supported mixed study fields")
    if plan["role"] not in ("wiring_rehearsal_used_data", "declared_study"):
        raise ValueError("Evidence role must be explicit")
    seeds = plan["seeds"]
    if not isinstance(seeds, list) or len(seeds) < 2 or len(seeds) != len(set(seeds)) or any(type(s) is not int for s in seeds):
        raise ValueError("Declare at least two distinct ordered integer seeds")
    if not plan["families"] or not np.isfinite(plan["weight_decay"]) or plan["weight_decay"] < 0:
        raise ValueError("Declare the families and AdamW decay")
    for family, item in plan["families"].items():
        _name(family)
        if (set(item) != {"runtime", "definition", "feedback_family", "recipes", "epochs", "endpoint_epochs", "stop_at_endpoint"}
                or item["runtime"] not in ("residual", "direct_q")):
            raise ValueError("Each family needs its complete numerical and selection definition")
        epochs = item["epochs"]
        if (not isinstance(epochs, list) or not epochs or any(type(v) is not int or v < 0 for v in epochs)
                or sorted(set(epochs)) != epochs or epochs[-1] < 1
                or type(item["stop_at_endpoint"]) is not bool or not set(item["endpoint_epochs"]) <= set(epochs)):
            raise ValueError("Invalid checkpoint or optimization-boundary declaration")
        if not item["recipes"]:
            raise ValueError("Declare at least one complete optimization recipe")
        for name, rates in item["recipes"].items():
            _name(name)
            if len(rates) != epochs[-1] or any(not np.isfinite(r) or r <= 0 for r in rates):
                raise ValueError("Give one positive learning rate for every training epoch")
        if item["runtime"] == "direct_q" and item["feedback_family"] != "direct_q":
            raise ValueError("Direct-Q models need their own coordinate-aware feedback")
    if not set(plan["subset_indices"]) <= {"train", "refit"}:
        raise ValueError("Subsets may only affect fitting phases")
    if plan["subset_indices"] and plan["role"] != "wiring_rehearsal_used_data":
        raise ValueError("Short fitting subsets are wiring checks, not declared studies")
    for indices in plan["subset_indices"].values():
        if not indices or any(type(i) is not int or i < 0 for i in indices) or len(indices) != len(set(indices)):
            raise ValueError("Use distinct nonnegative fitting rows")
    if not plan["adaptations"] or "fallback" in plan["adaptations"] or not plan["state_rules"]:
        raise ValueError("Declare ordinary adaptation and state menus")
    for name, spec in plan["adaptations"].items():
        _name(name)
        ScaledNonlinearSpec(**spec)
        if any(v["runtime"] == "direct_q" for v in plan["families"].values()) and spec["loss"] != "point_R":
            raise ValueError("The mixed study uses ordinary point_R feedback")
    for name, spec in plan["state_rules"].items():
        _name(name)
        ForecastStateSpec(**spec)
    AdaptationSpec(**plan["calibration"])
    ExecutionBudget.from_mapping(plan["budget"])
    if type(plan["round_seconds"]) is not int or plan["round_seconds"] < plan["budget"]["job_seconds"]:
        raise ValueError("Keep an explicit whole-program wall-clock allocation")
    if type(plan["minimum_per_basin"]) is not int or plan["minimum_per_basin"] < 1:
        raise ValueError("Declare minimum scoring support")
    validate_program(plan["composition"])
    expected = {member_name(f, s, state) for f in plan["families"] for s in seeds for state in ("S", "F")}
    if set(plan["composition"]["inputs"]) != expected:
        raise ValueError("Declare every complete and frozen member exactly once")
    existing = set(plan["composition"]["inputs"]) | {n["name"] for n in plan["composition"]["nodes"]}
    if not plan["menus"]:
        raise ValueError("Declare complete-system selection menus")
    for name, menu in plan["menus"].items():
        _name(name)
        if name in existing or not menu or len(menu) != len(set(menu)) or not set(menu) <= set(plan["composition"]["outputs"]):
            raise ValueError("Invalid system-selection menu")
    for family, seed in plan["refit_repeats"].items():
        if family not in plan["families"] or seed not in seeds:
            raise ValueError("Repeat a declared family and seed")
    for name, relative in plan["external_early_gates"].items():
        _name(name)
        if not isinstance(relative, str) or not relative:
            raise ValueError("Declare each external baseline's ready receipt")


def exact_state(a, b):
    """Compare model/optimizer/RNG state, never accepting a numerical tolerance."""
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError("State fields differ")
        for key in a:
            exact_state(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b):
            raise AssertionError("State sequence differs")
        for x, y in zip(a, b, strict=True):
            exact_state(x, y)
    elif a != b:
        raise AssertionError("State scalar differs")


class MixedStudy:
    """Execute one independently recoverable stage under a common explicit plan."""
    def __init__(self, source_root, configuration, output, *, progress=print):
        self.root = Path(source_root).resolve()
        self.config_path, self.out = _path(self.root, configuration), _path(self.root, output)
        self.plan = read_json(self.config_path)
        validate_plan(self.plan)
        self.config_sha = sha256(self.config_path)
        sources = self.plan["sources"] + [self.plan["early_bundle"], source_record(self.config_path, self.root)]
        self.sources = list({r["path"]:r for r in sources}.values())
        if any(not (self.root / r["path"]).resolve().is_relative_to(self.root) for r in self.sources):
            raise ValueError("A study source leaves its declared root")
        verify_records(self.sources, self.root)
        self.early_spec = read_json(_path(self.root, self.plan["early_bundle"]["path"]))
        if set(self.early_spec.get("grids", {})) != {"selection"}:
            raise ValueError("Early inputs must expose only the selection grid")
        self.progress, self.guard = progress, None
        self.budget = ExecutionBudget.from_mapping(self.plan["budget"])

    def _initialize(self):
        from datetime import datetime, timezone
        lock = self.out / "input-lock.json"
        if not self.out.exists():
            self.out.mkdir(parents=True)
            write_json(lock, dict(created_utc=timestamp(), configuration_sha256=self.config_sha,
                sources=self.sources, role=self.plan["role"], common_later_seal_required=True))
        saved = read_json(lock)
        if saved["configuration_sha256"] != self.config_sha:
            raise ValueError("Do not mix study configurations in one output directory")
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(saved["created_utc"])).total_seconds()
        if elapsed >= self.plan["round_seconds"]:
            raise TimeoutError("The original whole-study wall-clock allocation has elapsed")

    def run(self, action, *, family=None, recipe=None, seed=None, later_bundle=None):
        self._initialize()
        if action in ("fit", "select", "refit", "repeat-refit") and (self.out / "joint-freeze.json").exists():
            raise ValueError("Early choices cannot change after the common seal")
        if family is not None and family not in self.plan["families"]:
            raise ValueError("Undeclared family")
        if seed is not None and seed not in self.plan["seeds"]:
            raise ValueError("Undeclared seed")
        set_threads(self.budget)
        torch.use_deterministic_algorithms(True)
        started = time.monotonic()
        self.guard = ExecutionGuard(self.budget, self.root)
        try:
            if action == "fit":
                result = self.fit(family, recipe, seed)
            elif action == "select":
                result = self.select(family)
            elif action in ("refit", "repeat-refit"):
                result = self.refit(family, seed, repeat=action == "repeat-refit")
            elif action == "seal":
                result = self.seal()
            elif action in ("predict", "repeat-predict"):
                result = self.predict(family, seed, later_bundle, repeat=action == "repeat-predict")
            elif action == "evaluate":
                result = self.evaluate(later_bundle)
            else:
                raise ValueError("Undeclared mixed-study action")
            verify_records(self.sources, self.root)
            self.guard.check()
            self._announce(action + "-complete", family=family, seed=seed, seconds=time.monotonic() - started)
            return result
        except BaseException as exc:
            failures = self.out / "failures"
            failures.mkdir(exist_ok=True)
            write_json(failures / f"{time.time_ns()}-{action}.json", dict(created_utc=timestamp(),
                action=action, family=family, recipe=recipe, seed=seed, error=repr(exc),
                seconds=time.monotonic() - started, partial_epoch_not_adopted=True))
            raise
        finally:
            self.guard.close()

    def _announce(self, stage, **fields):
        row = dict(updated_utc=timestamp(), stage=stage, **fields)
        write_json(self.out / "current.json", row, replace=True)
        if self.progress is not None:
            self.progress(row)

    def _runtime(self, family, bundle=None):
        bundle = PreparedInputBundle(self.root, self.early_spec if bundle is None else bundle)
        item = self.plan["families"][family]
        cls = PreparedResidualRuntime if item["runtime"] == "residual" else PreparedDirectQRuntime
        return cls(bundle, {family:item["definition"]})

    def _report(self, folder):
        report = read_json(folder / "report.json")
        if report["status"] != "completed" or report["configuration_sha256"] != self.config_sha:
            raise ValueError("Incomplete stage or conflicting programme identity")
        verify_records(report["outputs"], self.root)
        return report

    def _finish(self, folder, **fields):
        result = dict(created_utc=timestamp(), status="completed", configuration_sha256=self.config_sha,
            resources=self.guard.check(), **fields,
            outputs=[source_record(p, self.root) for p in sorted(folder.rglob("*")) if p.is_file()])
        write_json(folder / "report.json", result)
        return result

    def _fit_folder(self, family, recipe, seed):
        return self.out / "fits" / family / f"{recipe}_s{seed}"

    def _refit_folder(self, family, seed, repeat=False):
        return self.out / ("repeat-refits" if repeat else "refits") / family / f"s{seed}"

    def _fit(self, family, recipe, seed, phase, maximum, checkpoints, folder):
        item = self.plan["families"][family]
        if recipe not in item["recipes"]:
            raise ValueError("Undeclared optimization recipe")
        rates = item["recipes"][recipe]
        folder.mkdir(parents=True, exist_ok=False)
        runtime = self._runtime(family)
        prepared = runtime.prepare(phase, family, indices=self.plan["subset_indices"].get(phase))
        validation = runtime.prepare("selection", family) if phase == "train" else prepared
        model, optimizer, rng = runtime.initial(family, learning_rate=rates[0], seed=seed,
            weight_decay=self.plan["weight_decay"])
        curve, saved, complete_epoch = [], {}, 0
        started = time.monotonic()
        self.guard.begin_training()
        for epoch in range(maximum + 1):
            rate = rates[max(0, epoch - 1)]
            row = dict(epoch=epoch, learning_rate=rate)
            if epoch:
                for group in optimizer.param_groups:
                    group["lr"] = rate
                begin = time.monotonic()
                row["training"] = runtime.train_epoch(model, optimizer, prepared, rng, self.guard)
                row["epoch_seconds"] = time.monotonic() - begin
                complete_epoch = epoch
            if epoch in checkpoints:
                dest = folder / f"epoch-{epoch:03d}"
                dest.mkdir()
                with (dest / "model.pt").open("xb") as stream:
                    torch.save(dict(model=model.specification(), state=model.state_dict()), stream)
                save_npz(dest / "prediction.npz", prediction=runtime.predict(model, validation))
                saved[str(epoch)] = {name:source_record(dest / filename, self.root)
                    for name, filename in (("model", "model.pt"), ("prediction", "prediction.npz"))}
            if epoch % 8 == 0 or epoch == maximum:
                runtime.save_training_state(folder / f"training-state-{epoch:03d}.pt", prepared,
                    model, optimizer, rng, completed_epoch=epoch)
            curve.append(row)
            write_json(folder / "progress.json", dict(updated_utc=timestamp(), last_complete_epoch=complete_epoch,
                seconds=time.monotonic() - started, resources=self.guard.check()), replace=True)
            if epoch % 4 == 0 or epoch == maximum:
                self._announce("fitting", family=family, recipe=recipe, seed=seed, phase=phase,
                    epoch=epoch, maximum=maximum, seconds=time.monotonic() - started)
        self.guard.end_training()
        final = saved[str(maximum)]
        restored = runtime.load_frozen(self.root / final["model"]["path"], family,
            expected_sha256=final["model"]["sha256"])
        np.testing.assert_array_equal(runtime.predict(restored, validation),
            load_npz(self.root / final["prediction"]["path"])["prediction"])
        state_path = folder / f"training-state-{maximum:03d}.pt"
        recovered = runtime.restore_training_state(state_path, prepared, expected_sha256=sha256(state_path))
        exact_state(model.state_dict(), recovered[0].state_dict())
        exact_state(optimizer.state_dict(), recovered[1].state_dict())
        exact_state(rng.bit_generator.state, recovered[2].bit_generator.state)
        if recovered[3] != maximum:
            raise AssertionError("Recovery epoch differs")
        write_json(folder / "curve.json", curve)
        return self._finish(folder, family=family, recipe=recipe, seed=seed, phase=phase,
            checkpoints=saved, training_state=source_record(state_path, self.root),
            completed_epochs=maximum, rows=len(prepared.dataset["issue"]),
            latest_fit_maturity=str((prepared.dataset["target_date"] + np.timedelta64(2, "D")).max()),
            save_reload_and_full_state_exact=True, parameters=sum(v.numel() for v in model.parameters()),
            seconds=time.monotonic() - started)

    def fit(self, family, recipe, seed):
        item = self.plan["families"][family]
        return self._fit(family, recipe, seed, "train", item["epochs"][-1], item["epochs"],
            self._fit_folder(family, recipe, seed))

    def _score(self, dataset, prediction, phase):
        calendar = self.plan["selection_calendar" if phase == "selection" else "evaluation_calendar"]
        mask = mature_score_mask(dataset, dataset["input_available"], **calendar)
        return joint_basin_score(dataset, prediction, mask, minimum_per_basin=self.plan["minimum_per_basin"])

    def _cache(self, runtime, phase, family, model_record, maturity):
        kw = dict(model_path=self.root / model_record["path"], model_sha256=model_record["sha256"],
                  latest_fit_maturity=maturity, guard=self.guard)
        if self.plan["families"][family]["runtime"] == "direct_q":
            return runtime.feedback_cache(phase, family, **kw)
        return prepare_feedback_cache(runtime, phase, family,
            feedback_family=self.plan["families"][family]["feedback_family"], **kw)

    def _stages(self, runtime, family, ds, cache, issued, days, recipe, seed):
        kw = dict(adaptation=ScaledNonlinearSpec(**self.plan["adaptations"][recipe]),
            calibration=AdaptationSpec(**self.plan["calibration"]), seed=seed,
            issued_mask=issued, event_days=days, guard=self.guard)
        if self.plan["families"][family]["runtime"] == "direct_q":
            return runtime.mature_stages(family, ds, cache, **kw)
        return run_mature_stages(ds, cache, self.plan["families"][family]["feedback_family"], **kw)

    def select(self, family):
        item = self.plan["families"][family]
        fit_reports = {(recipe, seed):self._report(self._fit_folder(family, recipe, seed))
            for recipe in item["recipes"] for seed in self.plan["seeds"]}
        folder = self.out / "selection" / family
        folder.mkdir(parents=True, exist_ok=False)
        runtime = self._runtime(family)
        ds, _, issued, days = runtime.bundle.grid("selection")
        scores = []
        for recipe in item["recipes"]:
            for epoch in item["epochs"]:
                points = [load_npz(self.root / fit_reports[recipe, seed]["checkpoints"][str(epoch)]["prediction"]["path"])["prediction"]
                          for seed in self.plan["seeds"]]
                scores.append(dict(recipe=recipe, epoch=epoch,
                    score=self._score(ds, np.mean(np.stack(points), axis=0), "selection")))
        chosen = min(scores, key=lambda row:(row["score"]["joint"], row["epoch"], list(item["recipes"]).index(row["recipe"])))
        write_json(folder / "checkpoint-scores.json", scores)
        write_json(folder / "model-choice.json", chosen)
        endpoint = chosen["epoch"] in item["endpoint_epochs"]
        write_json(folder / "adequacy.json", dict(endpoint=endpoint, stop_at_endpoint=item["stop_at_endpoint"]))
        if item["stop_at_endpoint"] and endpoint:
            raise RuntimeError("The selected terminal checkpoint requires review while later values remain closed")
        stored = {}
        for seed in self.plan["seeds"]:
            fit = fit_reports[chosen["recipe"], seed]
            model = fit["checkpoints"][str(chosen["epoch"])]["model"]
            ds, cache, issued, days, identity = self._cache(runtime, "selection", family, model, fit["latest_fit_maturity"])
            write_json(folder / f"cache-s{seed}.json", identity)
            for recipe in self.plan["adaptations"]:
                self._announce("feedback-selection", family=family, seed=seed, recipe=recipe)
                points, state, trace, contract = self._stages(runtime, family, ds, cache, issued, days, recipe, seed)
                destination = folder / "feedback" / f"{recipe}_s{seed}"
                destination.mkdir(parents=True)
                save_npz(destination / "predictions.npz", **points)
                save_npz(destination / "state.npz", **state)
                write_json(destination / "trace.json", trace)
                write_json(destination / "contract.json", contract)
                stored[seed, recipe] = points
            del cache
            gc.collect()
        first = next(iter(self.plan["adaptations"]))
        feedback_scores = []
        for recipe in ("fallback", *self.plan["adaptations"]):
            actual = first if recipe == "fallback" else recipe
            key = "calibrated" if recipe == "fallback" else "adapted_calibrated"
            mean = np.mean(np.stack([stored[s, actual][key] for s in self.plan["seeds"]]), axis=0)
            feedback_scores.append(dict(recipe=recipe, score=self._score(ds, mean, "selection")))
        feedback = min(feedback_scores, key=lambda row:row["score"]["joint"])["recipe"]
        actual = first if feedback == "fallback" else feedback
        state_scores, state_points = [], {}
        for rule, spec in self.plan["state_rules"].items():
            for seed in self.plan["seeds"]:
                combined, _ = aggregate_mature_stages(ds, stored[seed, actual],
                    specification=ForecastStateSpec(**spec), issued_mask=issued, event_days=days,
                    fallback=feedback == "fallback", guard=self.guard)
                state_points[rule, seed] = combined["S"]
            mean = np.mean(np.stack([state_points[rule, s] for s in self.plan["seeds"]]), axis=0)
            state_scores.append(dict(rule=rule, score=self._score(ds, mean, "selection")))
        rule = min(state_scores, key=lambda row:row["score"]["joint"])["rule"]
        members = {}
        for seed in self.plan["seeds"]:
            members[member_name(family, seed)] = state_points[rule, seed]
            members[member_name(family, seed, "F")] = stored[seed, actual]["frozen"]
        save_npz(folder / "members.npz", **members, **{k:ds[k] for k in IDENTITY})
        write_json(folder / "feedback-scores.json", feedback_scores)
        write_json(folder / "state-scores.json", state_scores)
        return self._finish(folder, family=family, model_choice=chosen, feedback_recipe=feedback,
            state_rule=rule, fit_reports=[source_record(self._fit_folder(family, r, s) / "report.json", self.root)
                                        for r, s in fit_reports],
            member_predictions=source_record(folder / "members.npz", self.root), later_values_loaded=False)

    def refit(self, family, seed, *, repeat=False):
        chosen = self._report(self.out / "selection" / family)["model_choice"]
        if repeat and self.plan["refit_repeats"].get(family) != seed:
            raise ValueError("Undeclared refit repeat")
        reference = self._report(self._refit_folder(family, seed)) if repeat else None
        folder = self._refit_folder(family, seed, repeat)
        result = self._fit(family, chosen["recipe"], seed, "refit", chosen["epoch"], [chosen["epoch"]], folder)
        if repeat:
            original = torch.load(self.root / reference["training_state"]["path"], map_location="cpu", weights_only=True)
            repeated = torch.load(self.root / result["training_state"]["path"], map_location="cpu", weights_only=True)
            exact_state(original, repeated)
            original_curve = read_json(self._refit_folder(family, seed) / "curve.json")
            repeated_curve = read_json(folder / "curve.json")
            strip_time = lambda rows:[{k:v for k,v in row.items() if k != "epoch_seconds"} for row in rows]
            exact_state(strip_time(original_curve), strip_time(repeated_curve))
            for key in ("model", "prediction"):
                a = reference["checkpoints"][str(chosen["epoch"])][key]
                b = result["checkpoints"][str(chosen["epoch"])][key]
                if key == "model":
                    exact_state(torch.load(self.root / a["path"], weights_only=True), torch.load(self.root / b["path"], weights_only=True))
                else:
                    exact_state(load_npz(self.root / a["path"]), load_npz(self.root / b["path"]))
            write_json(folder / "repeat-verification.json", dict(status="completed", family=family, seed=seed,
                configuration_sha256=self.config_sha, original=source_record(self._refit_folder(family, seed) / "report.json", self.root),
                repeated=source_record(folder / "report.json", self.root), full_state_and_curve_exact=True))
        return result

    def seal(self):
        destination = self.out / "joint-freeze.json"
        if destination.exists():
            raise FileExistsError(destination)
        selections, refits, sources, members = {}, {}, list(self.sources), {}
        first_issue = np.datetime64(self.plan["later_calendar"]["issue_start"], "D")
        for family in self.plan["families"]:
            folder = self.out / "selection" / family
            selected = self._report(folder)
            selections[family] = selected
            sources.append(source_record(folder / "report.json", self.root))
            data = load_npz(self.root / selected["member_predictions"]["path"])
            members.update({k:v for k,v in data.items() if k not in IDENTITY})
            for seed in self.plan["seeds"]:
                refolder = self._refit_folder(family, seed)
                fitted = self._report(refolder)
                if (fitted["phase"] != "refit" or fitted["seed"] != seed or fitted["family"] != family
                        or fitted["completed_epochs"] != selected["model_choice"]["epoch"]
                        or fitted["recipe"] != selected["model_choice"]["recipe"]
                        or np.datetime64(fitted["latest_fit_maturity"], "D") > first_issue):
                    raise ValueError("A required refit is inconsistent or not mature")
                refits[member_name(family, seed)] = fitted
                sources.append(source_record(refolder / "report.json", self.root))
        for family, seed in self.plan["refit_repeats"].items():
            self._report(self._refit_folder(family, seed, True))
            path = self._refit_folder(family, seed, True) / "repeat-verification.json"
            repeat = read_json(path)
            if repeat["configuration_sha256"] != self.config_sha or not repeat["full_state_and_curve_exact"]:
                raise ValueError("A prescribed repeat is not complete")
            verify_records([repeat["original"], repeat["repeated"]], self.root)
            sources.append(source_record(path, self.root))
        externals = {}
        for name, relative in self.plan["external_early_gates"].items():
            path = _path(self.root, relative)
            external = read_json(path)
            if (external.get("status") != "completed" or external.get("mixed_configuration_sha256") != self.config_sha
                    or external.get("later_values_loaded") is not False or not external.get("outputs")):
                raise ValueError("An external baseline has not completed its declared early programme")
            verify_records(external["outputs"], self.root)
            externals[name] = source_record(path, self.root)
            sources.append(externals[name])
        early = PreparedInputBundle(self.root, self.early_spec)
        ds, _, issued, _ = early.grid("selection")
        for family, selected in selections.items():
            saved = load_npz(self.root / selected["member_predictions"]["path"])
            for key in IDENTITY:
                np.testing.assert_array_equal(ds[key], saved[key])
        points = compose_points(self.plan["composition"], members, issued_mask=issued, guard=self.guard)
        choice = select_by_lead(ds, points, self.plan["menus"], issued_mask=issued,
            calendar=self.plan["selection_calendar"], basin_count=len(early.sites),
            minimum_per_basin=self.plan["minimum_per_basin"], guard=self.guard)
        program = deepcopy(self.plan["composition"])
        for name, selected in choice["selected"].items():
            program["nodes"].append(dict(name=name, op="by_lead", inputs=selected))
            program["outputs"].append(name)
        points = compose_points(program, members, issued_mask=issued, guard=self.guard)
        write_json(self.out / "system-choice.json", choice)
        save_npz(self.out / "selection-points.npz", **points, **{k:ds[k] for k in IDENTITY})
        sources += [source_record(self.out / name, self.root) for name in ("system-choice.json", "selection-points.npz")]
        lock = freeze_program(program, sources=sources,
            training_mature_through=early.spec["training"]["phases"]["selection"]["mature_through"],
            selection_mature_through=self.plan["selection_calendar"]["mature_through"])
        require_program_available(lock, source_root=self.root, first_issue=str(first_issue))
        value = dict(created_utc=timestamp(), status="completed", configuration_sha256=self.config_sha,
            selections=selections, refits=refits, external_gates=externals, program_lock=lock,
            later_calendar=self.plan["later_calendar"], all_declared_members_refit=True,
            all_declared_repeats_exact=True, later_values_loaded_before_seal=False,
            scope="Only the explicitly declared families and external gates, not unlisted paper baselines")
        write_json(destination, value)
        return value

    def require_later(self, relative):
        """Check the common seal before even opening the later bundle declaration."""
        seal = read_json(self.out / "joint-freeze.json")
        if seal.get("configuration_sha256") != self.config_sha or seal.get("status") != "completed":
            raise ValueError("A complete matching common seal is required")
        require_program_available(seal["program_lock"], source_root=self.root,
            first_issue=self.plan["later_calendar"]["issue_start"])
        for name, fitted in seal["refits"].items():
            verify_records(fitted["outputs"], self.root)
        for selected in seal["selections"].values():
            verify_records(selected["outputs"], self.root)
        for source in seal["external_gates"].values():
            external = read_json(self.root / source["path"])
            verify_records(external["outputs"], self.root)
        path = _path(self.root, relative)
        later = read_json(path)
        if (set(later.get("grids", {})) != {"development"}
                or any(later[key] != self.early_spec[key] for key in ("contract", "sites", "training", "scales"))):
            raise ValueError("Later data do not retain the declared fitting identity")
        entry = later["grids"]["development"]
        if any(entry[key] != value for key, value in self.plan["later_calendar"].items()):
            raise ValueError("Later input dates differ from the frozen calendar")
        release = self.out / "later-release.json"
        identity = source_record(path, self.root)
        if release.exists():
            previous = read_json(release)
            if previous["later_bundle"] != identity or previous["joint_freeze_sha256"] != sha256(self.out / "joint-freeze.json"):
                raise ValueError("The released later source or common seal changed")
        else:
            write_json(release, dict(created_utc=timestamp(), later_bundle=identity,
                joint_freeze_sha256=sha256(self.out / "joint-freeze.json"),
                all_declared_early_stages_complete=True, later_values_not_yet_loaded=True))
        return seal, later

    def predict(self, family, seed, later_bundle, *, repeat=False):
        seal, later = self.require_later(later_bundle)
        if repeat and self.plan["refit_repeats"].get(family) != seed:
            raise ValueError("Undeclared full-feedback repeat")
        destination = self.out / ("repeat-development" if repeat else "development") / member_name(family, seed)
        destination.mkdir(parents=True, exist_ok=False)
        selected = seal["selections"][family]
        fitted = self._report(self._refit_folder(family, seed, repeat))
        record = fitted["checkpoints"][str(selected["model_choice"]["epoch"])]["model"]
        runtime = self._runtime(family, later)
        ds, cache, issued, days, identity = self._cache(runtime, "development", family, record, fitted["latest_fit_maturity"])
        recipe = selected["feedback_recipe"]
        actual = next(iter(self.plan["adaptations"])) if recipe == "fallback" else recipe
        points, state, trace, contract = self._stages(runtime, family, ds, cache, issued, days, actual, seed)
        del cache
        gc.collect()
        combined, aggregation = aggregate_mature_stages(ds, points,
            specification=ForecastStateSpec(**self.plan["state_rules"][selected["state_rule"]]),
            issued_mask=issued, event_days=days, fallback=recipe == "fallback", guard=self.guard)
        save_npz(destination / "predictions.npz", **combined, **{k:ds[k] for k in IDENTITY})
        save_npz(destination / "head-state.npz", **state)
        save_npz(destination / "aggregate-state.npz", **aggregation["final_state"])
        save_npz(destination / "aggregate-weights.npz", weights=aggregation["weights"])
        write_json(destination / "trace.json", trace)
        write_json(destination / "contract.json", contract)
        write_json(destination / "aggregate-trace.json", aggregation["trace"])
        write_json(destination / "aggregate-contract.json", aggregation["contract"])
        write_json(destination / "cache.json", identity)
        result = self._finish(destination, family=family, seed=seed,
            prediction=source_record(destination / "predictions.npz", self.root),
            rows=len(ds["issue"]), issued=issued.sum(axis=0).tolist(), repeat=repeat)
        if repeat:
            original = self.out / "development" / member_name(family, seed)
            self._report(original)
            for name in ("predictions.npz", "head-state.npz", "aggregate-state.npz", "aggregate-weights.npz"):
                exact_state(load_npz(original / name), load_npz(destination / name))
            for name in ("trace.json", "contract.json", "aggregate-trace.json", "aggregate-contract.json"):
                exact_state(read_json(original / name), read_json(destination / name))
            write_json(destination / "repeat-verification.json", dict(status="completed",
                configuration_sha256=self.config_sha, predictions_states_and_traces_exact=True))
        return result

    def evaluate(self, later_bundle):
        seal, later = self.require_later(later_bundle)
        members, sources = {}, []
        reports = {}
        for family in self.plan["families"]:
            for seed in self.plan["seeds"]:
                folder = self.out / "development" / member_name(family, seed)
                reports[family, seed] = self._report(folder)
                source = source_record(folder / "report.json", self.root)
                sources.append(source)
                values = load_npz(folder / "predictions.npz")
                members[member_name(family, seed)] = values["S"]
                members[member_name(family, seed, "F")] = values["frozen"]
        for family, seed in self.plan["refit_repeats"].items():
            folder = self.out / "repeat-development" / member_name(family, seed)
            self._report(folder)
            value = read_json(folder / "repeat-verification.json")
            if value["configuration_sha256"] != self.config_sha or not value["predictions_states_and_traces_exact"]:
                raise ValueError("Complete the prescribed feedback repeats before scoring")
            sources.append(source_record(folder / "repeat-verification.json", self.root))
        folder = self.out / "evaluation"
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "predictions-sealed.json", dict(created_utc=timestamp(), sources=sources,
            configuration_sha256=self.config_sha, selection_changed=False))
        bundle = PreparedInputBundle(self.root, later)
        ds, _, issued, _ = bundle.grid("development")
        for family, seed in reports:
            saved = load_npz(self.root / reports[family, seed]["prediction"]["path"])
            for key in IDENTITY:
                np.testing.assert_array_equal(saved[key], ds[key])
        points = compose_points(seal["program_lock"]["program"], members, issued_mask=issued, guard=self.guard)
        save_npz(folder / "points.npz", **points, **{k:ds[k] for k in IDENTITY})
        scores = {name:self._score(ds, value, "development") for name, value in points.items()}
        write_json(folder / "scores.json", scores)
        return self._finish(folder, systems=len(points), later_rows=len(ds["issue"]),
            prediction_sources=sources, evidence_role=self.plan["role"],
            complete_paper_reproduction=False, original_data_reconstruction_included=False)


def main():
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--action", required=True, choices=("fit", "select", "refit", "repeat-refit", "seal", "predict", "repeat-predict", "evaluate"))
    parser.add_argument("--family")
    parser.add_argument("--recipe")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--later-bundle")
    args = parser.parse_args()
    study = MixedStudy(args.source_root, args.configuration, args.output,
        progress=lambda row: print(row, flush=True))
    with threadpool_limits(limits=study.budget.threads):
        study.run(args.action, family=args.family, recipe=args.recipe, seed=args.seed, later_bundle=args.later_bundle)


if __name__ == "__main__":
    main()
