"""Execute phase-explicit background adaptation alongside the retained study.

This revision corrects frozen ordinary graph inputs; training arithmetic is unchanged.
This controller keeps the original base-study outputs intact. A separate early
gate includes every new trajectory, selected control, refit, repeat and final
ordinary choice before later inputs may be opened.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import gc
from pathlib import Path
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.execution import ExecutionBudget, ExecutionGuard, set_threads
from runoff_response.fixed_background_continuation import basin_lead_weights, mean_three
from runoff_response.fixed_background_diagnostics import point_metrics
from runoff_response.io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json
from runoff_response.prepared_fusion_study import FusionStudy, prune_program
from runoff_response.prepared_input_bundle import PreparedInputBundle
from runoff_response.prepared_mixed_study import member_name
from runoff_response.prepared_point_program import compose_points, freeze_program, mature_score_mask, require_program_available
from runoff_response.prepared_residual_runtime import PreparedResidualRuntime
from runoff_response.prepared_tree_study import unique_records
from runoff_response.reproduction_comparison import exact_tree
from runoff_response.retained_fusion_inputs import local_path
from runoff_response.zero_safe_basin_score import CRITERION, select_by_lead
from prepare_fixed_background_continuation_v1 import Sources, array_identity
from background_risk_confirmation_inputs_v1 import BackgroundRiskConfirmationInputs
import background_risk_confirmation_metric_v1 as metric
import background_risk_confirmation_program_v3 as programme
import background_risk_confirmation_runtime_v1 as numeric

FORMAT = "background_risk_confirmation_study_v1"
FAMILIES = ("conditional_C", "projected_point_R", "projected_point_Z", "entity_film_huber", "ref_cmal")
NEURAL_GROUPS = ("C_full", "C_isolated_matched", "C_isolated_selected", "C_rho0_matched", "R_adapted", "Z_adapted")
IDENTITY = numeric.IDENTITY


class BackgroundRiskStudy:
    def __init__(self, root, configuration, *, resume=False, progress=print):
        self.root = Path(root).resolve()
        self.config_path = local_path(self.root, configuration)
        self.plan = read_json(self.config_path)
        required = {"format", "role", "scientific_design", "reservation", "effective_cohort", "metric_policy",
            "base_fusion_configuration", "input_configuration", "raw_root", "output", "programme", "sources",
            "budget", "maximum_extra_epochs", "fitting_indices"}
        if set(self.plan) != required or self.plan["format"] != FORMAT:
            raise ValueError("Declare the complete new background-study configuration")
        self.role = self.plan["role"]
        if self.role not in ("reserved_basin_confirmation", "wiring_rehearsal_used_data"):
            raise ValueError("Declare whether this is new confirmation or a used-data wiring check")
        self.sources = Sources(self.root)
        self.sources.add(self.config_path)
        for record in self.plan["sources"]:
            self.sources.add(record["path"], record)
        self.design = self.read_bound(self.plan["scientific_design"])
        self.reservation = self.read_bound(self.plan["reservation"])
        self.cohort = self.read_bound(self.plan["effective_cohort"])
        self.policy = self.read_bound(self.plan["metric_policy"])
        self.sites = metric.verify_policy(self.policy, self.root)
        if (self.policy["reservation"] != self.plan["reservation"]
                or self.policy["effective_cohort"] != self.plan["effective_cohort"]):
            raise ValueError("The background programme and metric do not share cohort evidence")
        self.fusion = FusionStudy(self.root, self.plan["base_fusion_configuration"], progress=None)
        self.mixed = self.fusion.mixed
        self.config = self.mixed.plan
        self.spec = self.mixed.early_spec
        self.config_sha = sha256(self.config_path)
        self.seeds = self.config["seeds"]
        if len(self.seeds) != 3 or self.spec["sites"] != self.sites:
            raise ValueError("Keep three ordered members and the complete effective cohort")
        if self.plan["programme"] != programme.build(self.seeds):
            raise ValueError("The unselected point graph or adaptation menu changed")
        self.maximum = self.plan["maximum_extra_epochs"]
        if type(self.maximum) is not int or not 0 <= self.maximum <= 8:
            raise ValueError("Invalid continuation extent")
        if self.role == "reserved_basin_confirmation":
            if (self.maximum != 8 or self.plan["fitting_indices"] or self.plan["input_configuration"] is None
                    or self.design.get("status") != "frozen"
                    or self.design.get("format") != "background_risk_confirmation_scientific_design_v1"
                    or self.design.get("adaptation_condition_ids") != [c["name"] for c in programme.adaptation_conditions()]):
                raise ValueError("A new confirmation requires the entire frozen fitting programme")
        for phase, indices in self.plan["fitting_indices"].items():
            if phase not in ("train", "refit") or not indices or len(indices) != len(set(indices)) or any(type(i) is not int or i < 0 for i in indices):
                raise ValueError("Only explicit used-data fitting subsets are supported")
        self.out = local_path(self.root, self.plan["output"])
        if self.out == self.root or self.out.is_relative_to(CODE) or self.mixed.out == self.out:
            raise ValueError("Use a separate background-output directory")
        if self.config["external_early_gates"].get("background_adaptation") != str((self.out/"early-ready.json").relative_to(self.root)):
            raise ValueError("The new background gate must be mandatory in the base common seal")
        self.budget = ExecutionBudget.from_mapping(self.plan["budget"])
        self.resume, self.progress, self.guard = resume, progress, None

    def read_bound(self, record):
        return self.sources.read(record["path"], record)[0]

    def _read(self, path):
        value, _ = self.sources.read(path)
        if value.get("status") != "completed" or value.get("configuration_sha256") != self.config_sha:
            raise ValueError("A background dependency is incomplete or from another configuration")
        for record in value.get("sources", []):
            self.sources.add(record["path"], record)
        for record in value.get("outputs", []):
            self.sources.add(record["path"], record)
        return value

    def _existing(self, path):
        return self._read(path) if path.exists() else None

    def _finish(self, path, **fields):
        verify_records(list(self.sources.records.values()), self.root)
        outputs = [source_record(p, self.root) for p in sorted(self.attempt.rglob("*")) if p.is_file()]
        record = dict(created_utc=timestamp(), status="completed", configuration_sha256=self.config_sha,
            role=self.role, sources=list(self.sources.records.values()), outputs=outputs,
            seconds=time.monotonic()-self.start, resources=self.guard.check(), **fields)
        write_json(path, record)
        if self.progress:
            self.progress(dict(stage=str(path.relative_to(self.out)), status="completed", seconds=record["seconds"]))
        return record

    @contextmanager
    def running(self, action, *, later_bundle=None):
        if later_bundle is None:
            if (self.mixed.out/"joint-freeze.json").exists():
                raise ValueError("New early adaptation is closed after the common seal")
        else:
            self.require_later(later_bundle)
        self.mixed._initialize()
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out/"execution.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            started = self.out/"started.json"
            if not started.exists():
                write_json(started, dict(created_utc=timestamp(), configuration_sha256=self.config_sha, role=self.role))
            elif read_json(started)["configuration_sha256"] != self.config_sha:
                raise ValueError("Do not reset the background study's original identity")
            self.attempt = self.out/"attempts"/(str(time.time_ns())+"-"+action)
            self.attempt.mkdir(parents=True, exist_ok=False)
            self.start = time.monotonic()
            self.guard = ExecutionGuard(self.budget, self.root)
            try:
                with threadpool_limits(limits=self.budget.threads):
                    yield
            except BaseException as exc:
                write_json(self.attempt/"failure.json", dict(created_utc=timestamp(), status="failed", action=action,
                    error=repr(exc), configuration_sha256=self.config_sha, sources=list(self.sources.records.values()),
                    partial_outputs_preserved=True))
                raise
            finally:
                self.guard.close()
                gc.collect()

    def _runtime(self, spec=None):
        definitions = {family:self.config["families"][family]["definition"] for family in FAMILIES}
        return PreparedResidualRuntime(PreparedInputBundle(self.root, spec or self.spec), definitions)

    def _prepared(self, runtime, phase, family):
        indices = self.plan["fitting_indices"].get(phase)
        result = runtime.prepare(phase, family, indices=indices)
        if phase in ("train", "refit"):
            numeric.validate_fitting(result, phase)
        if not np.array_equal(np.unique(result.dataset["site_index"]), np.arange(len(self.sites))):
            raise ValueError("Every declared phase must preserve all effective basins")
        return result

    def _selection(self, family):
        folder = self.mixed.out/"selection"/family
        selected = self.mixed._report(folder)
        self.sources.add(folder/"report.json")
        for record in selected["outputs"]:
            self.sources.add(record["path"], record)
        if selected["later_values_loaded"] or selected["model_choice"]["score"].get("criterion") != CRITERION:
            raise ValueError("Use only completed early NMSE selections")
        return selected

    def _origins(self, family, phase):
        selected = self._selection(family)
        choice = selected["model_choice"]
        origins = []
        for seed in self.seeds:
            folder = (self.mixed._fit_folder(family, choice["recipe"], seed) if phase == "train"
                      else self.mixed._refit_folder(family, seed))
            report = self.mixed._report(folder)
            report_record = self.sources.add(folder/"report.json")[1]
            if (report["family"] != family or report["seed"] != seed or report["phase"] != phase
                    or report["recipe"] != choice["recipe"]
                    or np.datetime64(report["latest_fit_maturity"]) > np.datetime64(numeric.FIT_BOUNDS[phase]["mature_through"])):
                raise ValueError("The original member is not a matching legal train/refit source")
            model = report["checkpoints"][str(choice["epoch"])]["model"]
            self.sources.add(model["path"], model)
            rate = self.config["families"][family]["recipes"][choice["recipe"]][max(choice["epoch"]-1, 0)]
            origins.append(dict(seed=seed, model=model, fit_report=report_record,
                latest_fit_maturity=report["latest_fit_maturity"], original_learning_rate=rate))
        return origins

    def _models(self, runtime, family, origins):
        return [runtime.load_frozen(self.sources.add(row["model"]["path"],row["model"])[0],family,
                    expected_sha256=row["model"]["sha256"]).eval() for row in origins]

    def prepare(self, phase):
        if phase not in ("train", "refit"):
            raise ValueError("Prepare train or refit explicitly")
        path = self.out/"prepared"/(phase+".json")
        done = self._existing(path)
        if done is not None:
            return done
        with self.running("prepare-"+phase):
            runtime = self._runtime()
            phases = ("train", "selection") if phase == "train" else ("refit",)
            origins = {family:self._origins(family, phase) for family in FAMILIES}
            phase_records = {}
            for data_phase in phases:
                points, identities, valid = {}, None, None
                for family in FAMILIES:
                    prepared = self._prepared(runtime, data_phase, family)
                    ds = prepared.dataset
                    current = {key:ds[key] for key in IDENTITY}
                    if identities is None:
                        identities = {k:v.copy() for k,v in current.items()}
                        valid = (np.ones_like(ds["y"],dtype=bool) if data_phase != "selection" else
                                 mature_score_mask(ds,ds["input_available"],**self.config["selection_calendar"]))
                    else:
                        for key in IDENTITY:
                            np.testing.assert_array_equal(identities[key],current[key],strict=True)
                    models = self._models(runtime,family,origins[family])
                    points[family] = np.stack([runtime.predict(model,prepared) for model in models])
                    if family in FAMILIES[:3]:
                        for i,model in enumerate(models):
                            np.testing.assert_array_equal(points[family][i],numeric.decoded_grid(model,prepared,self.guard),strict=True)
                    if data_phase == "selection":
                        selected = self._selection(family)
                        record = selected["member_predictions"]
                        saved = load_npz(self.sources.add(record["path"],record)[0])
                        for i,seed in enumerate(self.seeds):
                            np.testing.assert_array_equal(np.where(ds["input_available"],points[family][i],np.nan),
                                saved[member_name(family,seed,"F")],strict=True)
                    del models,prepared
                    gc.collect(); self.guard.check()
                background = np.stack([mean_three(points[family]) for family in FAMILIES[3:]])
                file = self.attempt/(data_phase+".npz")
                save_npz(file, **points, background=background, valid=valid, **identities)
                phase_records[data_phase] = source_record(file,self.root)
            rates = {family:origins[family][0]["original_learning_rate"] for family in FAMILIES[:3]}
            if any(len({r["original_learning_rate"] for r in origins[f]}) != 1 for f in FAMILIES[:3]):
                raise ValueError("Regional seeds must use their common selected recipe")
            conditions = programme.resolve_conditions(rates)
            if phase == "refit":
                early = self._read(self.out/"prepared/train.json")
                exact_tree(early["conditions"],conditions)
            return self._finish(path, phase=phase, phases=phase_records, origins=origins,
                                conditions=conditions, later_values_loaded=False)

    def _cache(self, preparation, phase, prepared):
        record = preparation["phases"][phase]
        cache = load_npz(self.sources.add(record["path"],record)[0])
        for key in IDENTITY:
            np.testing.assert_array_equal(cache[key],prepared.dataset[key],strict=True)
        expected = (np.ones_like(prepared.dataset["y"],dtype=bool) if phase != "selection" else
            mature_score_mask(prepared.dataset,prepared.dataset["input_available"],**self.config["selection_calendar"]))
        np.testing.assert_array_equal(cache["valid"],expected,strict=True)
        return cache

    def _rows(self, folder):
        rows = [read_json(path) for path in sorted((folder/"epochs").glob("*.json"))]
        if [row["epoch"] for row in rows] != list(range(len(rows))):
            raise ValueError("Restore contiguous epoch receipts from zero")
        if rows and not self.resume:
            raise FileExistsError("Partial trajectories require explicit same-configuration resume")
        for row in rows:
            if row["configuration_sha256"] != self.config_sha:
                raise ValueError("A saved epoch belongs to another programme")
            for key in ("state","predictions"):
                if key in row:
                    self.sources.add(row[key]["path"],row[key])
        return rows

    def _save_state(self, fit, folder, epoch, **fields):
        state = fit.state()
        path = self.attempt/f"epoch-{epoch:03d}.pt"
        with path.open("xb") as stream:
            torch.save(state,stream)
        exact_tree(state,torch.load(path,map_location="cpu",weights_only=True))
        row = dict(epoch=epoch,configuration_sha256=self.config_sha,state=source_record(path,self.root),**fields)
        write_json(folder/"epochs"/f"{epoch:03d}.json",row)
        return row

    def fit(self, condition_name):
        folder = self.out/"conditions"/condition_name
        path = folder/"report.json"
        done = self._existing(path)
        if done is not None:
            return done
        with self.running("fit-"+condition_name):
            preparation = self._read(self.out/"prepared/train.json")
            condition = next(c for c in preparation["conditions"] if c["name"] == condition_name)
            runtime = self._runtime(); family = condition["family"]
            train, selection = [self._prepared(runtime,p,family) for p in ("train","selection")]
            train_cache = self._cache(preparation,"train",train)
            select_cache = self._cache(preparation,"selection",selection)
            torch.manual_seed(20261028)
            models = self._models(runtime,family,preparation["origins"][family])
            fit = numeric.ConfirmationTrainer(models,train,condition,maximum_extra_epochs=self.maximum)
            rows = self._rows(folder)
            if rows:
                fit.restore(torch.load(self.root/rows[-1]["state"]["path"],map_location="cpu",weights_only=True))
                if fit.completed_epochs != rows[-1]["epoch"]:
                    raise ValueError("Restored epoch state and receipt differ")
            weights = basin_lead_weights(train.dataset["site_index"],train_cache["valid"])
            for epoch in range(len(rows),self.maximum+1):
                before = time.monotonic()
                trajectory = None if epoch == 0 else fit.train_epoch(train,train_cache["background"],weights,self.guard)
                arrays,metrics = numeric.evaluate_models(fit.models,selection,select_cache["background"],
                    select_cache[family],select_cache["valid"],condition,self.config["minimum_per_basin"],self.guard)
                if epoch == 0:
                    np.testing.assert_array_equal(arrays["members"],select_cache[family],strict=True)
                prediction = self.attempt/f"selection-{epoch:03d}.npz"
                save_npz(prediction,**arrays,**{key:selection.dataset[key] for key in IDENTITY})
                rows.append(self._save_state(fit,folder,epoch,selection=metrics,trajectory=trajectory,
                    predictions=source_record(prediction,self.root),epoch_seconds=time.monotonic()-before))
            chosen = min(rows,key=lambda row:(row["selection"]["joint_nmse"],row["epoch"]))
            return self._finish(path,condition=condition,epochs=rows,selected_epoch=chosen["epoch"],
                                later_values_loaded=False)

    def _export_models(self, states, specifications, group, condition, epoch, phase, origins):
        exports = []
        for seed,values,spec,origin in zip(self.seeds,states,specifications,origins,strict=True):
            path = self.attempt/group/f"s{seed}.pt"
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as stream:
                torch.save(dict(model=spec,state=values,background_confirmation=dict(
                    group=group,condition=condition,extra_epochs=epoch,fitting_phase=phase,seed=seed,
                    source_model=origin["model"],latest_fit_maturity=numeric.FIT_BOUNDS[phase]["mature_through"])),stream)
            exports.append(dict(seed=seed,model=source_record(path,self.root),
                latest_fit_maturity=numeric.FIT_BOUNDS[phase]["mature_through"]))
        return exports

    def select(self):
        path = self.out/"selection/report.json"
        done = self._existing(path)
        if done is not None:
            return done
        with self.running("select"):
            prep = self._read(self.out/"prepared/train.json")
            rows = {c["name"]:self._read(self.out/"conditions"/c["name"]/"report.json")["epochs"] for c in prep["conditions"]}
            choices = numeric.select_exports(rows,prep["conditions"],self.maximum)
            groups = {}
            for group,choice in choices.items():
                condition = next(c for c in prep["conditions"] if c["name"] == choice["condition"])
                row = rows[choice["condition"]][choice["epoch"]]
                state = torch.load(self.sources.add(row["state"]["path"],row["state"])[0],map_location="cpu",weights_only=True)
                if state["completed_epochs"] != choice["epoch"] or state["contract"]["confirmation_condition"] != condition:
                    raise ValueError("The exported selection state is not the declared endpoint")
                models = self._export_models(state["model_states"],state["contract"]["specifications"],
                    group,condition,choice["epoch"],"train",prep["origins"][condition["family"]])
                groups[group] = dict(**choice,family=condition["family"],condition_spec=condition,
                    early_state=row["state"],early_score=row["selection"],models=models)
            return self._finish(path,groups=groups,choices=choices,later_values_loaded=False)

    def refit(self, group, *, repeat=False):
        if group not in NEURAL_GROUPS or repeat and group != "C_full":
            raise ValueError("Use a declared exported group; repeat only the complete main C group")
        key = group+"_repeat" if repeat else group
        folder = self.out/"refits"/key
        done = self._existing(folder/"report.json")
        if done is not None:
            return done
        with self.running("refit-"+key):
            selected = self._read(self.out/"selection/report.json")["groups"][group]
            prep = self._read(self.out/"prepared/refit.json")
            family,condition = selected["family"],selected["condition_spec"]
            runtime = self._runtime(); prepared = self._prepared(runtime,"refit",family)
            cache = self._cache(prep,"refit",prepared)
            torch.manual_seed(20261028)
            fit = numeric.ConfirmationTrainer(self._models(runtime,family,prep["origins"][family]),
                prepared,condition,maximum_extra_epochs=selected["epoch"])
            rows = self._rows(folder)
            if rows:
                fit.restore(torch.load(self.root/rows[-1]["state"]["path"],map_location="cpu",weights_only=True))
                if fit.completed_epochs != rows[-1]["epoch"]:
                    raise ValueError("The restored refit epoch differs from its receipt")
            weights = basin_lead_weights(prepared.dataset["site_index"],cache["valid"])
            for epoch in range(len(rows),selected["epoch"]+1):
                trajectory = None if epoch == 0 else fit.train_epoch(prepared,cache["background"],weights,self.guard)
                rows.append(self._save_state(fit,folder,epoch,trajectory=trajectory))
            state = fit.state()
            arrays,summary = numeric.evaluate_models(fit.models,prepared,cache["background"],cache[family],
                cache["valid"],condition,self.config["minimum_per_basin"],self.guard)
            file = self.attempt/"training-predictions.npz"
            save_npz(file,**arrays,**{k:prepared.dataset[k] for k in IDENTITY})
            models = self._export_models(state["model_states"],state["contract"]["specifications"],group,
                condition,selected["epoch"],"refit",prep["origins"][family])
            if repeat:
                original = self._read(self.out/"refits"/group/"report.json")
                expected = torch.load(self.sources.add(original["state"]["path"],original["state"])[0],map_location="cpu",weights_only=True)
                exact_tree(state,expected)
                exact_tree(load_npz(self.sources.add(original["training_predictions"]["path"],original["training_predictions"])[0]),load_npz(file))
                for a,b in zip(original["models"],models,strict=True):
                    exact_tree(torch.load(self.root/a["model"]["path"],weights_only=True),torch.load(self.root/b["model"]["path"],weights_only=True))
            return self._finish(folder/"report.json",group=group,family=family,condition=condition,epoch=selected["epoch"],
                models=models,state=rows[-1]["state"],epochs=rows,training_summary=summary,
                training_predictions=source_record(file,self.root),repeat=repeat,
                full_state_models_and_predictions_exact=bool(repeat),later_values_loaded=False)

    def feedback(self, phase, group, seed, *, later_bundle=None, repeat=False):
        if group not in NEURAL_GROUPS or seed not in self.seeds or repeat and (phase != "development" or group != "C_full"):
            raise ValueError("Use a declared member feedback or main-group later repeat")
        if phase not in ("selection","development") or (phase=="development") != (later_bundle is not None):
            raise ValueError("Later feedback needs its explicit released bundle")
        key = group+"_repeat" if repeat else group
        path = self.out/"feedback"/phase/key/f"s{seed}.json"
        done = self._existing(path)
        if done is not None:
            return done
        with self.running(f"feedback-{phase}-{key}-{seed}",later_bundle=later_bundle):
            if phase == "selection":
                group_record = self._read(self.out/"selection/report.json")["groups"][group]
                spec = self.spec
            else:
                group_record = self._read(self.out/"refits"/key/"report.json")
                spec = read_json(local_path(self.root,later_bundle))
            member = next(x for x in group_record["models"] if x["seed"]==seed)
            self.sources.add(member["model"]["path"],member["model"])
            family = group_record["family"]
            selected = self._selection(family)
            result = numeric.feedback_member(self._runtime(spec),phase,family,member["model"],
                member["latest_fit_maturity"],self.config,selected,seed,self.root,self.guard)
            files = {"predictions.npz":dict(**result["predictions"],**result["identity"]),
                "head-state.npz":result["head_state"],"aggregate-state.npz":result["aggregation"]["final_state"],
                "aggregate-weights.npz":dict(weights=result["aggregation"]["weights"])}
            for name,values in files.items():
                save_npz(self.attempt/name,**values)
            for name,value in (("trace.json",result["head_trace"]),("contract.json",result["head_contract"]),
                ("aggregate-trace.json",result["aggregation"]["trace"]),("aggregate-contract.json",result["aggregation"]["contract"]),
                ("cache.json",result["cache_identity"])):
                write_json(self.attempt/name,value)
            if repeat:
                original = self._read(self.out/"feedback"/phase/group/f"s{seed}.json")
                for name in files:
                    record = next(r for r in original["outputs"] if Path(r["path"]).name==name)
                    exact_tree(load_npz(self.root/record["path"]),load_npz(self.attempt/name))
                for name in ("trace.json","contract.json","aggregate-trace.json","aggregate-contract.json"):
                    record = next(r for r in original["outputs"] if Path(r["path"]).name==name)
                    exact_tree(read_json(self.root/record["path"]),read_json(self.attempt/name))
            return self._finish(path,group=group,family=family,seed=seed,phase=phase,model=member["model"],
                prediction=source_record(self.attempt/"predictions.npz",self.root),
                latest_fit_maturity=member["latest_fit_maturity"],feedback_recipe=selected["feedback_recipe"],
                state_rule=selected["state_rule"],repeat=repeat,all_state_predictions_and_traces_exact=bool(repeat),
                later_values_loaded=phase=="development")

    def bias(self, phase):
        if phase not in ("train","refit"):
            raise ValueError("Bias coefficients may use only train/refit values")
        path = self.out/"bias"/(phase+".json")
        done = self._existing(path)
        if done is not None:
            return done
        with self.running("bias-"+phase):
            prep = self._read(self.out/"prepared"/(phase+".json"))
            runtime = self._runtime()
            prepared = self._prepared(runtime,phase,"conditional_C")
            cache = self._cache(prep,phase,prepared)
            selected = {} if phase=="train" else self._read(self.out/"bias/train.json")["selected"]
            all_rows,parameters = {},{}
            selection = self._prepared(runtime,"selection","conditional_C") if phase=="train" else None
            select_cache = self._cache(prep,"selection",selection) if phase=="train" else None
            for letter,family in zip(("C","R","Z"),FAMILIES[:3],strict=True):
                anchor = numeric.complete_point(cache[family],cache["background"])
                rules = numeric.BIAS_RULES if phase=="train" else (selected[letter]["rule"],)
                rows = []
                for rule in rules:
                    parameter = numeric.fit_bias(prepared,anchor,rule)
                    if phase=="train":
                        prediction = numeric.apply_bias(selection.dataset,
                            numeric.complete_point(select_cache[family],select_cache["background"]),parameter)
                        score = point_metrics(selection.dataset,prediction,select_cache["valid"],self.config["minimum_per_basin"])
                        rows.append(dict(rule=rule,parameters=parameter,selection=score))
                    else:
                        parameters[letter] = parameter
                if phase=="train":
                    all_rows[letter] = rows
                    selected[letter] = min(enumerate(rows),key=lambda x:(x[1]["selection"]["joint_nmse"],x[0]))[1]
                    parameters[letter] = selected[letter]["parameters"]
            return self._finish(path,phase=phase,selected=selected,parameters=parameters,
                                complete_early_menu=all_rows,later_values_loaded=False)

    def _all_points(self, phase, spec):
        base,records,identities = self.fusion._neural_members(phase)
        trees,tree_records,tree_identity = self.fusion._tree_members(phase)
        for record in (*records,*tree_records):
            self.sources.add(record["path"],record)
        ds,_,issued,_ = PreparedInputBundle(self.root,spec).grid(phase)
        self.fusion._aligned(ds,[*identities,tree_identity])
        base.update(trees); base["B"] = np.where(issued,ds["base"],np.nan)
        background = {state:np.stack([mean_three(np.stack([base[member_name(f,s,state)] for s in self.seeds]))
                                      for f in FAMILIES[3:]]) for state in ("F","S")}
        for group in NEURAL_GROUPS:
            group_members = []
            for seed in self.seeds:
                report = self._read(self.out/"feedback"/phase/group/f"s{seed}.json")
                record = report["prediction"]
                point = load_npz(self.sources.add(record["path"],record)[0])
                for key in IDENTITY:
                    np.testing.assert_array_equal(point[key],ds[key],strict=True)
                group_members.append(point)
            for state,key in (("F","frozen"),("S","S")):
                base[f"BR_{group}_{state}"] = numeric.complete_point(np.stack([p[key] for p in group_members]),background[state])
        bias = self._read(self.out/"bias"/("train.json" if phase=="selection" else "refit.json"))
        for letter,family in zip(("C","R","Z"),FAMILIES[:3],strict=True):
            for state in ("F","S"):
                anchor = numeric.complete_point(np.stack([base[member_name(family,s,state)] for s in self.seeds]),background[state])
                base[f"BR_{letter}_bias_{state}"] = numeric.apply_bias(ds,anchor,bias["parameters"][letter])
        if set(base) != set(self.plan["programme"]["composition"]["inputs"]):
            raise ValueError("The complete point programme lacks named inputs")
        return ds,issued,base

    def seal(self):
        path = self.out/"early-ready.json"
        done = self._existing(path)
        if done is not None:
            return done
        with self.running("seal"):
            prep = self._read(self.out/"prepared/train.json")
            selected = self._read(self.out/"selection/report.json")
            condition_ids = [c["name"] for c in prep["conditions"]]
            if condition_ids != self.design["adaptation_condition_ids"]:
                raise ValueError("The final gate lacks a declared adaptation condition")
            for name in condition_ids:
                self._read(self.out/"conditions"/name/"report.json")
            for group in NEURAL_GROUPS:
                refit = self._read(self.out/"refits"/group/"report.json")
                if (refit["condition"] != selected["groups"][group]["condition_spec"]
                        or refit["epoch"] != selected["groups"][group]["epoch"]):
                    raise ValueError("An exported group was not refitted at its selected endpoint")
            repeated = self._read(self.out/"refits/C_full_repeat/report.json")
            if not repeated["full_state_models_and_predictions_exact"]:
                raise ValueError("Complete the prescribed whole main-group refit repeat")
            self._read(self.out/"bias/refit.json")
            old_ready = self.fusion.out/"early-ready.json"
            base_ready = self.sources.read(old_ready)[0]
            if base_ready["status"] != "completed" or base_ready["mixed_configuration_sha256"] != self.mixed.config_sha:
                raise ValueError("The retained tree and base fusion programme is not ready")
            for record in base_ready["outputs"]:
                self.sources.add(record["path"],record)
            ds,issued,inputs = self._all_points("selection",self.spec)
            spec = deepcopy(self.plan["programme"])
            programme.validate_ordinary_inputs(spec)
            points = compose_points(spec["composition"],inputs,issued_mask=issued,guard=self.guard)
            choices = select_by_lead(ds,points,spec["menus"],issued_mask=issued,
                calendar=self.config["selection_calendar"],basin_count=len(self.sites),
                minimum_per_basin=self.config["minimum_per_basin"],guard=self.guard)
            graph = deepcopy(spec["composition"])
            for name,choice in choices["selected"].items():
                graph["nodes"].append(dict(name=name,op="by_lead",inputs=choice)); graph["outputs"].append(name)
            graph = prune_program(graph,[*spec["report_outputs"],*spec["menus"]])
            reported = compose_points(graph,inputs,issued_mask=issued,guard=self.guard)
            write_json(self.attempt/"choices.json",choices)
            save_npz(self.attempt/"selection-points.npz",**reported,**{k:ds[k] for k in IDENTITY})
            sources = unique_records(list(self.sources.records.values()) +
                [source_record(self.attempt/name,self.root) for name in ("choices.json","selection-points.npz")])
            lock = freeze_program(graph,sources=sources,training_mature_through="2009-01-02",selection_mature_through="2009-01-02")
            require_program_available(lock,source_root=self.root,first_issue="2009-01-02")
            write_json(self.attempt/"program-lock.json",lock)
            return self._finish(path,mixed_configuration_sha256=self.mixed.config_sha,later_values_loaded=False,
                scientific_design_sha256=self.plan["scientific_design"]["sha256"],
                reservation_sha256=self.plan["reservation"]["sha256"],effective_cohort_sha256=self.plan["effective_cohort"]["sha256"],
                new_confirmation_programme_complete=True,refit_and_repeat_complete=True,effective_sites=self.sites,
                condition_ids=condition_ids,program_lock=lock,choices=choices,
                selection_points=source_record(self.attempt/"selection-points.npz",self.root))

    def require_later(self, bundle):
        if self.role == "reserved_basin_confirmation":
            inputs = BackgroundRiskConfirmationInputs(self.root,self.plan["input_configuration"],self.plan["raw_root"],progress=None)
            inputs.require_later(str(self.mixed.config_path.relative_to(self.root)),str(self.mixed.out.relative_to(self.root)))
        self.mixed.require_later(bundle)
        ready = self._read(self.out/"early-ready.json")
        require_program_available(ready["program_lock"],source_root=self.root,first_issue="2009-01-02")
        return ready

    def evaluate(self, later_bundle):
        path = self.out/"evaluation/report.json"
        done = self._existing(path)
        if done is not None:
            return done
        with self.running("evaluate",later_bundle=later_bundle):
            for seed in self.seeds:
                repeated = self._read(self.out/"feedback/development/C_full_repeat"/f"s{seed}.json")
                if not repeated["all_state_predictions_and_traces_exact"]:
                    raise ValueError("Complete each prescribed mature-state main-group repeat")
            ready = self._read(self.out/"early-ready.json")
            ds,issued,inputs = self._all_points("development",read_json(local_path(self.root,later_bundle)))
            points = compose_points(ready["program_lock"]["program"],inputs,issued_mask=issued,guard=self.guard)
            save_npz(self.attempt/"points.npz",**points,**{k:ds[k] for k in IDENTITY})
            valid = mature_score_mask(ds,issued,**self.config["evaluation_calendar"])
            metrics = {name:point_metrics(ds,point,valid,self.config["minimum_per_basin"]) for name,point in points.items()
                       if name in ready["program_lock"]["program"]["outputs"]}
            write_json(self.attempt/"metrics.json",metrics)
            return self._finish(path,rows=len(ds["issue"]),sites=self.sites,output_names=list(metrics),
                prediction=source_record(self.attempt/"points.npz",self.root),
                metrics=source_record(self.attempt/"metrics.json",self.root),
                selections=ready["choices"]["selected"],later_values_loaded=True,
                independent_confirmation=self.role=="reserved_basin_confirmation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root","configuration","action"):
        parser.add_argument("--"+name,required=True)
    for name in ("phase","condition","group","later-bundle"):
        parser.add_argument("--"+name)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--repeat",action="store_true")
    args = parser.parse_args()
    study = BackgroundRiskStudy(args.source_root,args.configuration,resume=args.resume)
    set_threads(study.budget)
    torch.use_deterministic_algorithms(True)
    if args.action == "prepare":
        study.prepare(args.phase)
    elif args.action == "fit":
        study.fit(args.condition)
    elif args.action == "select":
        study.select()
    elif args.action == "refit":
        study.refit(args.group,repeat=args.repeat)
    elif args.action == "feedback":
        study.feedback(args.phase,args.group,args.seed,later_bundle=args.later_bundle,repeat=args.repeat)
    elif args.action == "bias":
        study.bias(args.phase)
    elif args.action == "seal":
        study.seal()
    elif args.action == "evaluate":
        study.evaluate(args.later_bundle)
    else:
        raise ValueError("Unknown background study action")


if __name__ == "__main__":
    main()
