"""Rebuild the retained study's inputs from explicit local public sources.

Only orchestration is new. Numerical work calls the existing public readers,
historical baseline, preprocessing, calendar, scale and issuance operators.
No research module, prior study clock, download or implicit cache is used.
This reproduces an already inspected study; it is not independent confirmation.
"""
from copy import deepcopy
from pathlib import Path
import gc
import pickle
import shutil
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import conditional_residual_scale as auxiliary
from .data import load_phase
from .execution import ExecutionGuard
from .forecast_arrivals import attach_observations, frozen_grid_inputs, issue_grid
from .historical_baseline import prepare_history
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json
from .mature_calendar import _range_before_values, build_training
from .paper_inputs import PaperInputs
from .prepared_input_bundle import PreparedInputBundle
from .prepared_point_program import require_program_available
from .raw_inputs import history_bank
from .refreshed_data import equal_basin_weights

FORMAT = "retained_fusion_raw_inputs_v1"
IDENTITY = ("issue", "target_date", "site_index")
CONTRACT = dict(units="mm/day", leads=[1, 7], context_length=128,
                historical_cutoff_days=2, observation_delay_days=2)
CALENDARS = dict(
    selection=dict(issue_start="2008-01-02", issue_stop="2009-01-01", observation_start="2007-01-01"),
    development=dict(issue_start="2009-01-02", issue_stop="2015-01-01", observation_start="2008-01-01"))
ACTIONS = ("raw", "history", "early-training", "supplement", "assemble", "scales",
           "selection-grid", "early-bundle", "development-grid", "later-bundle")


def local_path(root, relative):
    root = Path(root).resolve()
    value = Path(relative)
    path = (root / value).resolve()
    if value.is_absolute() or not path.is_relative_to(root):
        raise ValueError("Paths must remain relative to their explicit root")
    return path


def pad_missing_calendar(panel, days=7):
    """Append calendar positions, never invented observations or covariates."""
    result = {k: v.copy() for k, v in panel.items()}
    stop = panel["dates"][-1] + np.timedelta64(1, "D")
    result["dates"] = np.r_[panel["dates"], np.arange(stop, stop + np.timedelta64(days, "D"))]
    for key in ("Q", "P", "T"):
        result[key] = np.r_[panel[key], np.full(days, np.nan)]
    result["A_only"] = np.r_[panel["A_only"], np.zeros(days, bool)]
    return result


def apply_auxiliary(bundle, dataset, j, *, first_issue):
    """Keep fitted scale maturity and the original half-shrinkage arithmetic."""
    maturity = bundle.get("maximum_fitting_label_maturity")
    if (maturity is None or np.isnat(np.datetime64(maturity))
            or np.datetime64(maturity) > np.datetime64(first_issue)):
        raise ValueError("Auxiliary fitting labels are not mature at first issue")
    if bundle["lead"] != (1, 7)[j]:
        raise ValueError("Auxiliary model belongs to the other lead")
    baseline = bundle["station_amplitude"]
    x, names = auxiliary.feature_matrix(dataset, j, baseline, True)
    if names != bundle["feature_names"]:
        raise ValueError("Auxiliary feature order changed")
    station = baseline[dataset["site_index"]]
    prediction = bundle["model"].predict(x) * station
    value = np.stack((.5 * (station + prediction), station), axis=-1).astype(np.float32)
    if not np.isfinite(value).all() or np.any(value <= 0):
        raise ValueError("Auxiliary scales must be finite and positive")
    return value


class RetainedFusionInputs:
    def __init__(self, source_root, configuration, raw_root, *, progress=print):
        self.root, self.raw_root = Path(source_root).resolve(), Path(raw_root).resolve()
        self.configuration = local_path(self.root, configuration)
        self.plan = read_json(self.configuration)
        if (set(self.plan) != {"format", "role", "contract", "calendars", "sources_manifest",
                "input_settings", "output", "sources"} or self.plan["format"] != FORMAT
                or self.plan["role"] not in ("reproduction_of_used_data", "synthetic_contract_check")
                or self.plan["contract"] != CONTRACT or self.plan["calendars"] != CALENDARS):
            raise ValueError("Declare the exact retained-study input contract and evidence role")
        self.sources_path = self.checked(self.plan["sources_manifest"])
        self.settings_path = self.checked(self.plan["input_settings"])
        for record in self.plan["sources"]:
            self.checked(record)
        self.out = local_path(self.root, self.plan["output"])
        self.code = Path(__file__).resolve().parents[2]
        required = [source_record(p, self.root) for p in (
            Path(__file__), self.code / "src/runoff_response/paper_inputs.py",
            self.code / "scripts/rebuild_historical.py")]
        if any(r not in self.plan["sources"] for r in required):
            raise ValueError("Bind this orchestrator and the original public input workers")
        if self.out == self.root or self.out.is_relative_to(self.code) or self.code.is_relative_to(self.out):
            raise ValueError("Keep new outputs separate from the source package")
        self.early, self.supplement_root = self.out / "early", self.out / "supplement-2006-2008"
        self.training, self.scales, self.grids = (self.out / name for name in
            ("mature-training", "auxiliary-scales", "independent-grid"))
        self.api = PaperInputs(self.sources_path, self.raw_root, self.settings_path, self.early)
        self.sites, self.budget, self.progress = self.api.sites, self.api.budget, progress
        if self.plan["role"] == "reproduction_of_used_data" and len(self.sites) != 44:
            raise ValueError("This retained experiment reproduces the complete 44-basin study")
        raw = self.api.sources
        raw_files = [r[k] for r in raw["entries"] for k in ("flow", "forcing")]
        raw_files += [raw["weather"][k] for k in ("metadata", "coordinate_audit")]
        protected = [self.configuration, self.sources_path, self.settings_path,
                     local_path(self.raw_root, raw["weather"]["cache"])]
        protected += [local_path(self.raw_root, r["path"]) for r in raw_files]
        if any(p == self.out or p.is_relative_to(self.out) or self.out.is_relative_to(p) for p in protected):
            raise ValueError("A rebuild output overlaps an input or its raw cache")
        self.config_sha = sha256(self.configuration)

    def checked(self, record):
        path = local_path(self.root, record["path"])
        verify_records([record], self.root)
        return path

    def inspect(self):
        return dict(status="configuration_inspected", role=self.plan["role"], sites=self.sites,
            output=str(self.out), raw_root=str(self.raw_root), contract=deepcopy(CONTRACT),
            calendars=deepcopy(CALENDARS), actions=list(ACTIONS), budget=self.budget.as_dict(),
            numerical_values_loaded=False, output_initialized=False,
            full_reproduction_performed=False)

    def identity(self):
        return dict(input_configuration_sha256=self.config_sha,
            raw_root=str(self.raw_root), role=self.plan["role"], sites=self.sites)

    def run(self, action, *, mixed_configuration=None, neural_output=None):
        if action not in ACTIONS:
            raise ValueError("Unknown input rebuilding action")
        for record in self.plan["sources"] + [self.plan["sources_manifest"], self.plan["input_settings"]]:
            self.checked(record)
        if sha256(self.configuration) != self.config_sha:
            raise ValueError("Input configuration changed")
        lock = self.out / "input-lock.json"
        if not self.out.exists():
            self.out.mkdir(parents=True)
            write_json(lock, dict(created_utc=timestamp(), **self.identity()))
        elif not lock.exists() or any(read_json(lock).get(k) != v for k, v in self.identity().items()):
            raise ValueError("Existing outputs belong to another input reconstruction")
        control = self.out / "actions"
        control.mkdir(exist_ok=True)
        success, failure = control / f"{action}-complete.json", control / f"{action}-failure.json"
        if success.exists() or failure.exists():
            raise FileExistsError("Preserve this action; verify completion or diagnose failure before a new run")
        before = {p for p in self.out.rglob("*") if p.is_file()}
        started = time.monotonic()
        try:
            with threadpool_limits(limits=self.budget.threads):
                if action == "raw":
                    self.early.mkdir(exist_ok=False)
                    self.api.prepare_raw()
                elif action == "history":
                    self.history()
                elif action == "early-training":
                    self.api.prepare_training(self.early / "history")
                elif action == "supplement":
                    self.supplement()
                elif action == "assemble":
                    result = build_training(self.early / "training", [self.supplement_root / "evaluation"], self.training)
                    if result["sites"] != self.sites or any(min(result["phases"][p]["basin_counts"]) < n
                            for p, n in (("train", 180), ("selection", 20))):
                        raise ValueError("Record quality exclusions explicitly; never replace a basin")
                elif action == "scales":
                    self.fit_scales()
                elif action.endswith("-grid"):
                    self.grid(action.split("-")[0], mixed_configuration=mixed_configuration, neural_output=neural_output)
                elif action == "early-bundle":
                    self.bundle("selection")
                else:
                    self.bundle("development", mixed_configuration=mixed_configuration, neural_output=neural_output)
            outputs = [source_record(p, self.root) for p in sorted(self.out.rglob("*"))
                       if p.is_file() and p not in before and p not in (success, failure)]
            value = dict(created_utc=timestamp(), status="completed", action=action,
                seconds=time.monotonic() - started, outputs=outputs, **self.identity())
            write_json(success, value)
            if self.progress is not None:
                self.progress(dict(action=action, status="completed", seconds=value["seconds"]))
            return value
        except BaseException as exc:
            write_json(failure, dict(created_utc=timestamp(), status="stopped", action=action,
                error=repr(exc), preserve_outputs=True, seconds=time.monotonic() - started, **self.identity()))
            raise

    def history(self):
        raw = self.api.raw_manifest()
        rows = []
        with_guard = ExecutionGuard(self.budget, self.out)
        try:
            for entry in raw["entries"]:
                verify_records([entry["panel"]], self.early)
                panel = load_npz(self.early / entry["panel"]["path"])
                for horizon in (3, 9):
                    ds, _ = prepare_history(panel, horizon)
                    dates = ds["target_date"]
                    rows.append(dict(site=entry["site"], horizon=horizon,
                        train=int((dates < np.datetime64("1999-01-01")).sum()),
                        selection=int(((dates >= np.datetime64("1999-01-01")) &
                                       (dates < np.datetime64("2000-01-01"))).sum())))
                with_guard.check()
            failed = [r for r in rows if r["train"] < 180 or r["selection"] < 60]
            write_json(self.early / "history-coverage.json", dict(rows=rows, failed=failed, no_replacement=True))
            if failed:
                raise ValueError("Historical support failed; record exclusions before fitting")
            return self.api.rebuild_history(self.code)
        finally:
            with_guard.close()

    def supplement(self):
        self.supplement_root.mkdir(parents=True, exist_ok=False)
        # Copy only the small manifests and frozen preprocessing. All numerical
        # supplement values are rebuilt by PaperInputs, not copied from history.
        for relative in ("raw-training/manifest.json", "training/manifest.json",
                         "training/scalers.json", "training/response-preprocessing.json"):
            destination = self.supplement_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.early / relative, destination)
        plan = dict(format="paper_input_evaluation_v1", created_utc=timestamp(), evidence="input_reconstruction",
            study_role=self.plan["role"], training_manifest_sha256=sha256(self.early / "training/manifest.json"),
            source_manifest_sha256=sha256(self.sources_path),
            phase=dict(issue_start="2006-01-02", target_stop="2009-01-01", minimum_rows=20),
            observation_start="2005-01-01", observation_stop="2009-01-01",
            weather_start="2006-01-01", weather_stop="2009-01-01")
        path = self.supplement_root / "plan.json"
        write_json(path, plan)
        return PaperInputs(self.sources_path, self.raw_root, self.settings_path, self.supplement_root
                           ).prepare_evaluation(self.early / "history", path)

    def paired(self, phase):
        manifest = read_json(self.training / "manifest.json")
        if manifest["sites"] != self.sites or phase not in ("train", "selection", "refit"):
            raise ValueError("Fitting basin order or phase changed")
        permitted = ("train", "selection") if phase == "refit" else (phase,)
        _range_before_values(self.training, manifest, permitted, np.datetime64("2008-12-31"))
        parts = [load_phase(self.training, p) for p in permitted]
        ds = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if phase == "refit" else parts[0]
        if phase == "refit":
            ds["weight"] = equal_basin_weights(ds["site_index"], basins=len(self.sites))
        latest = np.datetime64("2008-01-02" if phase == "train" else "2009-01-02")
        if (ds["target_date"] + np.timedelta64(2, "D")).max() > latest or not np.isfinite(ds["y"]).all():
            raise ValueError("Fitting labels are not mature or finite")
        return ds

    def fit_scales(self):
        self.scales.mkdir(parents=True, exist_ok=False)
        guard = ExecutionGuard(self.budget, self.out)
        phases, models, reports = {}, {}, []
        try:
            train, selection = self.paired("train"), self.paired("selection")
            for stage in ("selection", "refit"):
                fit = train if stage == "selection" else self.paired("refit")
                destinations = dict(train=train, selection=selection) if stage == "selection" else dict(refit=fit)
                fixed = np.empty((len(self.sites), 2))
                predictions = {k: np.empty_like(ds["base"]) for k, ds in destinations.items()}
                latest = str((fit["target_date"] + np.timedelta64(2, "D")).max())
                for j, lead in enumerate((1, 7)):
                    baseline = auxiliary.station_scale(fit, j, len(self.sites))
                    fixed[:, j] = baseline
                    x, names = auxiliary.feature_matrix(fit, j, baseline, True)
                    y = auxiliary.absolute_residual(fit, j) / baseline[fit["site_index"]]
                    model = auxiliary.build().fit(x, y, sample_weight=auxiliary.equal_station_weights(
                        fit["site_index"], len(self.sites)))
                    bundle = dict(model=model, station_amplitude=baseline, feature_names=names,
                        maximum_fitting_label_maturity=latest, lead=lead, role=stage)
                    path = self.scales / "models" / f"{stage}_d{lead}.pkl"
                    path.parent.mkdir(exist_ok=True)
                    with path.open("xb") as stream:
                        pickle.dump(bundle, stream, protocol=5)
                    with path.open("rb") as stream:
                        restored = pickle.load(stream)
                    for key, ds in destinations.items():
                        xx, nn = auxiliary.feature_matrix(ds, j, baseline, True)
                        if nn != names:
                            raise ValueError("Auxiliary feature order changed")
                        p = model.predict(xx) * baseline[ds["site_index"]]
                        np.testing.assert_array_equal(p, restored["model"].predict(xx) * baseline[ds["site_index"]])
                        predictions[key][:, j] = p
                    models[f"{stage}_d{lead}"] = source_record(path, self.root)
                    reports.append(dict(stage=stage, lead=lead, rows=len(y), latest_fit_maturity=latest))
                    guard.check()
                    del x, y, model, restored, bundle, xx
                    gc.collect()
                for key, ds in destinations.items():
                    station = fixed[ds["site_index"]]
                    values = np.stack((.5 * (station + predictions[key]), station), axis=-1).astype(np.float32)
                    if not np.isfinite(values).all() or np.any(values <= 0):
                        raise ValueError("Auxiliary scales must be finite and positive")
                    path = self.scales / f"{key}.npz"
                    save_npz(path, scale_info=values, raw_amplitude=predictions[key], station_amplitude=fixed,
                             **{k: ds[k] for k in IDENTITY})
                    phases[key] = source_record(path, self.root)
            write_json(self.scales / "manifest.json", dict(created_utc=timestamp(), stations=self.sites,
                phases=phases, models=models, fits=reports, shrinkage_to_station=.5, same_sample_two_stage=True,
                sources=[source_record(p, self.root) for p in (self.configuration,
                    self.training / "manifest.json", Path(__file__))], resources=guard.check(),
                no_post_2008_numerical_values_decoded=True))
        finally:
            guard.close()

    def require_later(self, mixed_configuration, neural_output):
        if mixed_configuration is None or neural_output is None:
            raise ValueError("Later raw values require the exact new configuration and common seal")
        from .prepared_mixed_study import MixedStudy
        mixed = MixedStudy(self.root, mixed_configuration, neural_output, progress=None)
        if (mixed.plan["early_bundle"] != source_record(self.out / "early-bundle.json", self.root)
                or source_record(self.configuration, self.root) not in mixed.plan["sources"]):
            raise ValueError("Common seal belongs to another input reconstruction")
        path = mixed.out / "joint-freeze.json"
        seal = read_json(path)
        if seal.get("status") != "completed" or seal.get("configuration_sha256") != mixed.config_sha:
            raise ValueError("Complete the new common seal before reading later numerical inputs")
        from .prepared_mixed_study import member_name
        expected_members = {member_name(f, s) for f in mixed.plan["families"] for s in mixed.plan["seeds"]}
        if (set(seal["selections"]) != set(mixed.plan["families"])
                or set(seal["refits"]) != expected_members
                or seal.get("later_calendar") != mixed.plan["later_calendar"]
                or seal.get("all_declared_members_refit") is not True
                or seal.get("all_declared_repeats_exact") is not True
                or seal.get("later_values_loaded_before_seal") is not False):
            raise ValueError("Common seal omits required members, repeats or temporal declarations")
        require_program_available(seal["program_lock"], source_root=self.root,
                                  first_issue=CALENDARS["development"]["issue_start"])
        if set(seal["external_gates"]) != set(mixed.plan["external_early_gates"]):
            raise ValueError("Common seal lacks a required external programme")
        for report in [*seal["selections"].values(), *seal["refits"].values()]:
            verify_records(report["outputs"], self.root)
        for name, record in seal["external_gates"].items():
            if record["path"] != mixed.plan["external_early_gates"][name]:
                raise ValueError("Common seal external gate path changed")
            gate = read_json(self.checked(record))
            if (gate.get("status") != "completed" or gate.get("mixed_configuration_sha256") != mixed.config_sha
                    or gate.get("later_values_loaded") is not False):
                raise ValueError("An external programme is incomplete")
            verify_records(gate["outputs"], self.root)
        return source_record(path, self.root)

    def grid(self, phase, *, mixed_configuration=None, neural_output=None):
        if phase not in CALENDARS:
            raise ValueError("Unknown prediction grid")
        release = self.require_later(mixed_configuration, neural_output) if phase == "development" else None
        rule = CALENDARS[phase]
        start, stop = rule["issue_start"], rule["issue_stop"]
        root = self.grids / phase
        root.mkdir(parents=True, exist_ok=False)
        training = read_json(self.early / "training/manifest.json")
        if training["sites"] != self.sites:
            raise ValueError("Preprocessing has a different basin order")
        preprocessing = [training[k] for k in ("scalers", "response_preprocessing")]
        verify_records(preprocessing, self.early / "training")
        scalers, base_meta = [read_json(self.early / "training" / r["path"]) for r in preprocessing]
        stats = {training["sites"][r["site_index"]]: r for r in training["statistics"]}
        guard = ExecutionGuard(self.budget, self.out)
        try:
            write_json(root / "access-start.json", dict(created_utc=timestamp(), phase=phase,
                role=self.plan["role"], common_seal=release, observation_start=rule["observation_start"],
                observation_stop=stop, raw_compressed_blocks_may_contain_later_bytes=True))
            weather, sources, extraction = self.api.weather(self.sites,
                str(np.datetime64(start) - np.timedelta64(1, "D")),
                str(np.datetime64(stop) - np.timedelta64(1, "D")), guard)
            write_json(root / "weather-provenance.json", dict(sources=sources, extraction=extraction))
            save_npz(root / "weather.npz", **weather)
            parts, banks, quality, history_sources = [], [], [], []
            bank_dates = None
            for i, site in enumerate(self.sites):
                entry = self.api.entries[site]
                panel, qc = self.api.panel(site, rule["observation_start"], stop)
                if bank_dates is not None:
                    np.testing.assert_array_equal(bank_dates, panel["dates"])
                bank_dates = panel["dates"].copy()
                banks.append(history_bank(panel, scalers["sequence"]))
                panel = pad_missing_calendar(panel)
                cps = []
                for horizon in (3, 9):
                    folder = self.early / "history" / f"{site}-h{horizon}"
                    report, path = read_json(folder / "report.json"), folder / "before-2004.joblib"
                    fold = next(r for r in report["folds"] if r["prediction_year"] == 2004)
                    if report["status"] != "completed" or sha256(path) != fold["model_sha256"]:
                        raise ValueError("Fixed historical checkpoint changed")
                    cp = joblib.load(path)
                    if (cp["site"], cp["horizon"], cp["year"], cp["last_target"]) != (
                            site, horizon, 2004, fold["last_target"]):
                        raise ValueError("Wrong fixed historical checkpoint")
                    cps.append(cp)
                    history_sources += [source_record(p, self.root) for p in (path, folder / "report.json")]
                g = issue_grid(panel, weather["dates"], weather["precipitation"][i], issue_start=start, issue_stop=stop)
                ds, take = frozen_grid_inputs(panel, g, site_index=i, topography=entry["topography"],
                    original_scale=stats[site]["q_scale"], q90=stats[site]["q90"], scalers=scalers,
                    base_metadata=base_meta, baselines=cps)
                labels = attach_observations(g, panel, observation_stop=stop)
                ds.update({k: v[take] for k, v in labels.items()})
                parts.append(ds)
                quality.append(dict(site=site, quality=qc, calendar_rows=len(g["issue"]),
                    issuable_by_lead=g["input_available"].sum(axis=0).tolist(),
                    unavailable_anchor=int((~g["anchor_valid"]).sum())))
                guard.check()
            ds = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            order = np.lexsort((ds["issue"].astype(np.int64), ds["site_index"]))
            ds = {k: v[order] for k, v in ds.items()}
            if len(set(zip(ds["site_index"].tolist(), ds["issue"].astype(int).tolist()))) != len(ds["issue"]):
                raise ValueError("Duplicated basin/issue pair")
            sm = read_json(self.scales / "manifest.json")
            if sm["stations"] != self.sites:
                raise ValueError("Auxiliary scales have a different basin order")
            scale = np.empty((len(ds["issue"]), 2, 2), np.float32)
            for j, lead in enumerate((1, 7)):
                role = "selection" if phase == "selection" else "refit"
                record = sm["models"][f"{role}_d{lead}"]
                with self.checked(record).open("rb") as stream:
                    fitted = pickle.load(stream)
                if fitted["role"] != role:
                    raise ValueError("Auxiliary fit uses a different phase")
                scale[:, j] = apply_auxiliary(fitted, ds, j, first_issue=ds["issue"].min())
                history_sources.append(record)
            ds["scale_info"] = scale
            mask = ds["input_available"] & ds["observation_valid"]
            if phase == "selection":
                mask &= ds["maturity"] <= np.datetime64("2009-01-02")
            else:
                mask &= ds["target_date"] < np.datetime64("2015-01-01")
            counts = [[int((mask[:, j] & (ds["site_index"] == i)).sum()) for i in range(len(self.sites))] for j in (0, 1)]
            if phase == "selection" and min(n for group in counts for n in group) < 20:
                raise ValueError("Record independent selection coverage exclusions before training")
            save_npz(root / "data.npz", **ds)
            save_npz(root / "bank.npz", sites=np.array(self.sites), dates=bank_dates, sequence=np.stack(banks))
            write_json(root / "manifest.json", dict(created_utc=timestamp(), status="completed", sites=self.sites,
                phase=phase, context_length=128, independent_issuance=True,
                bank=dict(path="bank.npz", sha256=sha256(root / "bank.npz")),
                data=source_record(root / "data.npz", self.root), bank_record=source_record(root / "bank.npz", self.root),
                score_counts_by_lead=counts, quality=quality, common_seal=release,
                sources=[source_record(p, self.root) for p in (self.configuration, self.sources_path,
                    self.early / "training/manifest.json", self.early / "training/scalers.json",
                    self.early / "training/response-preprocessing.json", self.scales / "manifest.json",
                    Path(__file__))] + history_sources,
                resources=guard.check(), numerical_targets_attached_after_issue_mask=True))
        finally:
            guard.close()

    def bundle(self, phase, *, mixed_configuration=None, neural_output=None):
        if phase not in CALENDARS:
            raise ValueError("Unknown bundle phase")
        if phase == "development":
            self.require_later(mixed_configuration, neural_output)
        rule = CALENDARS[phase]
        specification = dict(format="runoff_response_prepared_input_bundle_v1", contract=deepcopy(CONTRACT),
            sites=self.sites, study_role=self.plan["role"],
            training=dict(directory=str(self.training.relative_to(self.root)),
                manifest_sha256=sha256(self.training / "manifest.json"), history_stop="2009-01-01",
                refit_phases=["train", "selection"], phases={
                    "train": dict(target_start="2000-01-01", target_stop="2008-01-01", mature_through="2008-01-02"),
                    "selection": dict(target_start="2008-01-01", target_stop="2009-01-01", mature_through="2009-01-02")}),
            scales=dict(directory=str(self.scales.relative_to(self.root)),
                manifest_sha256=sha256(self.scales / "manifest.json"), phases=["train", "selection", "refit"]),
            grids={phase: dict(directory=str((self.grids / phase).relative_to(self.root)),
                manifest_sha256=sha256(self.grids / phase / "manifest.json"), issue_start=rule["issue_start"],
                issue_stop=rule["issue_stop"], observed_target_stop=rule["issue_stop"], history_stop=rule["issue_stop"])})
        loader = PreparedInputBundle(self.root, specification)
        if phase == "selection":
            for name in ("train", "selection", "refit"):
                ds = loader.paired(name)
                loader.scales_for(name, ds)
        loader.grid(phase)
        path = self.out / ("early-bundle.json" if phase == "selection" else "later-bundle.json")
        write_json(path, specification)
        return specification
