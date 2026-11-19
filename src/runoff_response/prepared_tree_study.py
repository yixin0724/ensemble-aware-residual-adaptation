"""Tree fitting and calibration held behind the mixed study's common seal.

This coordinator uses the existing HGB and calibration kernels. It completes
every declared role and refit before publishing the mandatory external receipt.
It never grants later access independently of the associated MixedStudy.
"""
from contextlib import contextmanager
import gc
from pathlib import Path
import pickle
import time

import numpy as np

from . import component_tree as tree
from .execution import ExecutionGuard
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json
from .occurrence_adaptation import AdaptationSpec
from .prepared_input_bundle import PreparedInputBundle
from .prepared_mixed_study import IDENTITY, MixedStudy, _path, exact_state
from .prepared_tree_runtime import PreparedTreeRuntime, calibrate_tree_points


FORMAT = "runoff_response_prepared_tree_study_v1"


def unique_records(records):
    result = {}
    for record in records:
        previous = result.setdefault(record["path"], record)
        if previous != record:
            raise ValueError("Conflicting source records for one path")
    return list(result.values())


class TreeStudy:
    def __init__(self, source_root, configuration, *, progress=print):
        self.root = Path(source_root).resolve()
        self.config_path = _path(self.root, configuration)
        self.plan = read_json(self.config_path)
        required = {"format", "mixed_configuration", "mixed_output", "output", "programs",
                    "menus", "calibrations", "refit_repeats", "repeat_prediction",
                    "stop_at_endpoint", "sources"}
        if set(self.plan) != required or self.plan["format"] != FORMAT:
            raise ValueError("Declare the complete tree study configuration")
        self.mixed = MixedStudy(self.root, self.plan["mixed_configuration"],
                                self.plan["mixed_output"], progress=progress)
        self.out = _path(self.root, self.plan["output"])
        self.config_sha = sha256(self.config_path)
        self.runtime = PreparedTreeRuntime(PreparedInputBundle(self.root, self.mixed.early_spec),
                                           self.plan["programs"])
        self.selection_stages = self.runtime.role_stages(self.plan["menus"])
        if any(type(self.plan[key]) is not bool for key in ("repeat_prediction", "stop_at_endpoint")):
            raise ValueError("Declare repeat and endpoint decisions explicitly")
        repeats = self.plan["refit_repeats"]
        if len(repeats) != len(set(repeats)) or not set(repeats) <= {
                f"{role}_d{lead}" for role in self.selection_stages for lead in (1, 7)}:
            raise ValueError("Only declared role/lead refits can be repeated")
        self.calibrations = {name:AdaptationSpec(**spec) for name,spec in self.plan["calibrations"].items()}
        if (not self.calibrations or set(self.calibrations) & {"F", "S"}
                or any(not name.isalnum() for name in self.calibrations)):
            raise ValueError("Declare named ordinary tree calibrations")
        receipt = str((self.out / "early-ready.json").relative_to(self.root))
        if receipt not in self.mixed.plan["external_early_gates"].values():
            raise ValueError("Tree completion must be mandatory in the common seal")
        self.sources = unique_records(self.plan["sources"] + self.mixed.sources +
                                      [source_record(self.config_path, self.root)])
        for record in self.sources:
            _path(self.root, record["path"])
        verify_records(self.sources, self.root)
        self.progress, self.guard = progress, None

    @contextmanager
    def running(self, action, *, later=False):
        self.mixed._initialize()
        if not later and (self.mixed.out / "joint-freeze.json").exists():
            raise ValueError("Tree training and choices are closed after the common seal")
        self.out.mkdir(parents=True, exist_ok=True)
        lock = self.out / "input-lock.json"
        if not lock.exists():
            write_json(lock, dict(created_utc=timestamp(), configuration_sha256=self.config_sha,
                mixed_configuration_sha256=self.mixed.config_sha, sources=self.sources))
        saved = read_json(lock)
        if (saved["configuration_sha256"] != self.config_sha
                or saved["mixed_configuration_sha256"] != self.mixed.config_sha):
            raise ValueError("The tree study output belongs to another configuration")
        self.guard = ExecutionGuard(self.mixed.budget, self.root)
        begin = time.monotonic()
        try:
            yield
            verify_records(self.sources, self.root)
            self.guard.check()
            if self.progress:
                self.progress(dict(action=action, seconds=time.monotonic()-begin, tree_completed=True))
        except BaseException as exc:
            write_json(self.out / "failures" / f"{time.time_ns()}-{action}.json",
                dict(created_utc=timestamp(), error=repr(exc), action=action,
                     seconds=time.monotonic()-begin, partial_outputs_preserved=True))
            raise
        finally:
            self.guard.close()

    def _report(self, folder):
        value = read_json(folder / "report.json")
        if (value.get("status") != "completed" or value.get("configuration_sha256") != self.config_sha
                or value.get("mixed_configuration_sha256") != self.mixed.config_sha):
            raise ValueError("A required tree stage has a different or incomplete identity")
        verify_records(value["outputs"], self.root)
        return value

    def _finish(self, folder, *, later=False, **fields):
        value = dict(created_utc=timestamp(), status="completed", configuration_sha256=self.config_sha,
            mixed_configuration_sha256=self.mixed.config_sha, later_values_loaded=later,
            resources=self.guard.check(), **fields,
            outputs=[source_record(p,self.root) for p in sorted(folder.rglob("*")) if p.is_file()])
        write_json(folder / "report.json", value)
        return value

    def _folder(self, phase, lead, role, *, repeat=False):
        return self.out / ("repeat-refits" if repeat else phase) / f"{role}_d{lead}"

    def required_stages(self, phase):
        if phase == "train":
            return {str(lead):self.selection_stages for lead in (1, 7)}
        if phase != "refit":
            raise ValueError("Declare train or refit")
        selected = self._report(self.out / "selection")["iteration_choices"]
        return {str(lead):{role:tuple(sorted({requirements[role]
            for program in self.runtime.programs
            if role in (requirements := tree.requirements(program, selected[str(lead)][program]["iteration"]))}))
            for role in self.selection_stages} for lead in (1, 7)}

    def fit(self, phase, lead, role, *, repeat=False):
        if phase not in ("train", "refit") or lead not in (1,7) or role not in self.selection_stages:
            raise ValueError("Undeclared tree fitting job")
        if repeat and (phase != "refit" or f"{role}_d{lead}" not in self.plan["refit_repeats"]):
            raise ValueError("Undeclared tree refit repeat")
        counts = self.required_stages(phase)[str(lead)][role]
        original = self._report(self._folder(phase,lead,role)) if repeat else None
        folder = self._folder(phase,lead,role,repeat=repeat)
        with self.running("repeat-refit" if repeat else "fit"):
            folder.mkdir(parents=True, exist_ok=False)
            prepared = self.runtime.prepare(phase,lead,role,
                indices=self.mixed.plan["subset_indices"].get(phase))
            begin = time.monotonic()
            model = self.runtime.fit(prepared,max(counts),guard=self.guard)
            seconds = time.monotonic()-begin
            with (folder / "model.pkl").open("xb") as stream:
                pickle.dump(model,stream,protocol=5)
            with (folder / "model.pkl").open("rb") as stream:
                restored = pickle.load(stream)
            probe = prepared.x[:256]
            exact_state(tree.staged_outputs(model,probe,counts,role),
                        tree.staged_outputs(restored,probe,counts,role))
            prefixes = {str(count):tree.prefix_state(model,count) for count in counts}
            if original is not None:
                exact_state(prefixes, original["prefixes"])
                with _path(self.root,original["model"]["path"]).open("rb") as stream:
                    prior = pickle.load(stream)
                exact_state(tree.staged_outputs(prior,prepared.x,counts,role),
                            tree.staged_outputs(model,prepared.x,counts,role))
                del prior
            fields = dict(fit_phase=phase,lead=lead,role=role,stages=list(counts),
                iterations=max(counts),rows=len(prepared.y),input_features=prepared.feature_names,
                latest_fit_maturity=prepared.latest_fit_maturity,prefixes=prefixes,
                fitting_seconds=seconds,model=source_record(folder / "model.pkl",self.root),
                training_probe_exact=True,repeat=repeat)
            del prepared,restored
            gc.collect()
            if phase == "train":
                ds,bank,_,_ = self.runtime.bundle.grid("selection")
                x,names = tree.features(ds,bank,ds["scale_info"],(1,7).index(lead))
                if names != fields["input_features"]:
                    raise ValueError("Selection features differ from fitted tree features")
                raw = tree.staged_outputs(model,x,counts,role)
                save_npz(folder / "selection.npz",**{f"stage{n}":v for n,v in raw.items()},
                         **{key:ds[key] for key in IDENTITY})
                fields["prediction"] = source_record(folder / "selection.npz",self.root)
            value = self._finish(folder,**fields)
            if repeat:
                write_json(folder / "repeat-verification.json",dict(status="completed",
                    configuration_sha256=self.config_sha,
                    original=source_record(self._folder(phase,lead,role)/"report.json",self.root),
                    repeated=source_record(folder/"report.json",self.root),
                    fitted_prefixes_and_full_training_predictions_exact=True))
            return value

    def _fitted_records(self, phase):
        needed = self.required_stages(phase)
        records,sources = {},[]
        first = np.datetime64(self.mixed.early_spec["grids"]["selection"]["issue_start"]
            if phase == "train" else self.mixed.plan["later_calendar"]["issue_start"],"D")
        for lead in (1,7):
            for role,counts in needed[str(lead)].items():
                folder = self._folder(phase,lead,role)
                record = self._report(folder)
                if (record["fit_phase"] != phase or record["role"] != role or record["lead"] != lead
                        or record["stages"] != list(counts) or record["iterations"] != max(counts)
                        or record["later_values_loaded"] or record["repeat"]
                        or np.datetime64(record["latest_fit_maturity"],"D") > first):
                    raise ValueError("Required tree fit has wrong role, phase, iterations or maturity")
                records[f"{role}_d{lead}"] = record
                sources.extend([source_record(folder / "report.json",self.root),*record["outputs"]])
        return records,unique_records(sources)

    def select(self):
        with self.running("select"):
            records,sources = self._fitted_records("train")
            folder = self.out / "selection"
            folder.mkdir(parents=True,exist_ok=False)
            ds,_,mask,days = self.runtime.bundle.grid("selection")
            raw = {}
            for record in records.values():
                values = load_npz(_path(self.root,record["prediction"]["path"]))
                for key in IDENTITY:
                    np.testing.assert_array_equal(values.pop(key),ds[key])
                raw[record["role"],record["lead"]] = {int(key[5:]):v for key,v in values.items()}
            choices = self.runtime.choose_iterations(ds,raw,self.plan["menus"],
                calendar=self.mixed.plan["selection_calendar"],minimum_per_basin=self.mixed.plan["minimum_per_basin"])
            endpoints = {str(lead):[program for program in self.runtime.programs
                if choices[str(lead)][program]["iteration"] == self.plan["menus"][program][-1]] for lead in (1,7)}
            write_json(folder / "iteration-choices.json",choices)
            write_json(folder / "adequacy.json",dict(endpoints=endpoints,stop_at_endpoint=self.plan["stop_at_endpoint"]))
            if self.plan["stop_at_endpoint"] and any(endpoints.values()):
                raise RuntimeError("A tree iteration endpoint needs review before later access")
            points = self.runtime.decode_points(ds,raw,choices)
            calibrated = calibrate_tree_points(ds,points,self.calibrations,issued_mask=mask,event_days=days,
                selection_calendar=self.mixed.plan["selection_calendar"],
                minimum_per_basin=self.mixed.plan["minimum_per_basin"],guard=self.guard)
            self._save_calibration(folder,ds,calibrated)
            return self._finish(folder,iteration_choices=choices,calibration_choices=calibrated["choices"],
                fit_sources=sources,member_predictions=source_record(folder/"points.npz",self.root))

    def _save_calibration(self, folder, ds, calibrated):
        save_npz(folder/"points.npz",**calibrated["points"],**{key:ds[key] for key in IDENTITY})
        for (program,name),state in calibrated["states"].items():
            save_npz(folder/f"{program}-{name}-state.npz",**state)
        write_json(folder/"calibration.json",dict(choices=calibrated["choices"],scores=calibrated["scores"],
            contracts={f"{p}|{s}":v for (p,s),v in calibrated["contracts"].items()}))

    def verify_early(self):
        selected = self._report(self.out/"selection")
        _,training = self._fitted_records("train")
        refits,refitting = self._fitted_records("refit")
        sources = [*self.sources,*training,*refitting,*selected["outputs"],
                   source_record(self.out/"selection/report.json",self.root)]
        for key in self.plan["refit_repeats"]:
            folder = self.out/"repeat-refits"/key
            repeated = self._report(folder)
            proof = read_json(folder/"repeat-verification.json")
            if (proof["status"] != "completed" or proof["configuration_sha256"] != self.config_sha
                    or not proof["fitted_prefixes_and_full_training_predictions_exact"]
                    or not repeated["repeat"] or repeated["fit_phase"] != "refit"):
                raise ValueError("A prescribed tree refit repeat is incomplete")
            verify_records([proof["original"],proof["repeated"]],self.root)
            sources += [*repeated["outputs"],source_record(folder/"repeat-verification.json",self.root)]
        return selected,refits,unique_records(sources)

    def seal(self):
        with self.running("seal"):
            selected,refits,sources = self.verify_early()
            value = dict(created_utc=timestamp(),status="completed",configuration_sha256=self.config_sha,
                mixed_configuration_sha256=self.mixed.config_sha,later_values_loaded=False,
                programs=list(self.runtime.programs),required_refits=list(refits),
                iteration_choices=selected["iteration_choices"],calibration_choices=selected["calibration_choices"],
                required_repeats=self.plan["refit_repeats"],outputs=sources)
            write_json(self.out/"early-ready.json",value)
            return value

    def predict(self, later_bundle, *, repeat=False):
        if repeat and not self.plan["repeat_prediction"]:
            raise ValueError("Tree later repeat was not declared")
        # Validate the global seal before parsing even the later specification.
        _,later = self.mixed.require_later(later_bundle)
        with self.running("repeat-predict" if repeat else "predict",later=True):
            selected,refits,_ = self.verify_early()
            folder = self.out/("repeat-development" if repeat else "development")
            folder.mkdir(parents=True,exist_ok=False)
            runtime = PreparedTreeRuntime(PreparedInputBundle(self.root,later),self.runtime.programs)
            ds,mask,days,raw = runtime.grid_outputs("development",refits,self.required_stages("refit"),guard=self.guard)
            points = runtime.decode_points(ds,raw,selected["iteration_choices"])
            calibrated = calibrate_tree_points(ds,points,self.calibrations,issued_mask=mask,event_days=days,
                frozen_choices=selected["calibration_choices"],guard=self.guard)
            self._save_calibration(folder,ds,calibrated)
            value = self._finish(folder,later=True,repeat=repeat,
                member_predictions=source_record(folder/"points.npz",self.root),rows=len(ds["issue"]))
            if repeat:
                original = self._report(self.out/"development")
                for name in ("points.npz",*[f"{p}-{s}-state.npz" for p,s in calibrated["states"]]):
                    exact_state(load_npz(self.out/"development"/name),load_npz(folder/name))
                exact_state(read_json(self.out/"development/calibration.json"),read_json(folder/"calibration.json"))
                write_json(folder/"repeat-verification.json",dict(status="completed",
                    configuration_sha256=self.config_sha,predictions_states_and_contracts_exact=True,
                    original=source_record(self.out/"development/report.json",self.root),
                    repeated=source_record(folder/"report.json",self.root)))
            return value


def main():
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",required=True)
    parser.add_argument("--configuration",required=True)
    parser.add_argument("--action",required=True,choices=("fit","repeat-refit","select","seal","predict","repeat-predict"))
    parser.add_argument("--phase",choices=("train","refit"))
    parser.add_argument("--lead",type=int)
    parser.add_argument("--role")
    parser.add_argument("--later-bundle")
    args = parser.parse_args()
    study = TreeStudy(args.source_root,args.configuration)
    with threadpool_limits(limits=study.mixed.budget.threads):
        if args.action in ("fit","repeat-refit"):
            study.fit(args.phase,args.lead,args.role,repeat=args.action=="repeat-refit")
        elif args.action in ("predict","repeat-predict"):
            study.predict(args.later_bundle,repeat=args.action=="repeat-predict")
        else:
            getattr(study,args.action)()


if __name__ == "__main__":
    main()
