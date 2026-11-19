"""Select neural/tree point programs before the shared later-data release.

Candidate forecasts and comparison scope are explicit configuration, not hidden
module defaults. Deployment prunes unused candidate nodes only after selection;
the full menu and its scores remain in the early receipt.
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from .execution import ExecutionGuard
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json
from .prepared_input_bundle import PreparedInputBundle
from .prepared_mixed_study import IDENTITY, _path, member_name
from .prepared_point_program import (compose_points, freeze_program, require_program_available,
    select_by_lead, validate_program)
from .prepared_tree_study import TreeStudy, unique_records


FORMAT = "runoff_response_prepared_fusion_study_v1"


def prune_program(program, outputs):
    validate_program(program)
    known = set(program["inputs"]) | {node["name"] for node in program["nodes"]}
    if not outputs or len(outputs) != len(set(outputs)) or not set(outputs) <= known:
        raise ValueError("Declare the outputs to preserve after selection")
    needed = set(outputs)
    nodes = []
    for node in reversed(program["nodes"]):
        if node["name"] in needed:
            nodes.append(deepcopy(node))
            needed.update(node["inputs"])
    # Keep the input contract complete, including models needed for auxiliary
    # comparisons and audit. Only unnecessary arithmetic nodes are pruned.
    result = dict(format=program["format"],inputs=list(program["inputs"]),
                  nodes=list(reversed(nodes)),outputs=list(outputs))
    validate_program(result)
    return result


class FusionStudy:
    def __init__(self, source_root, configuration, *, progress=print):
        self.root = Path(source_root).resolve()
        self.config_path = _path(self.root,configuration)
        self.plan = read_json(self.config_path)
        if (set(self.plan) != {"format","tree_configuration","output","composition","menus","report_outputs","sources"}
                or self.plan["format"] != FORMAT):
            raise ValueError("Declare the complete fusion selection configuration")
        self.tree = TreeStudy(self.root,self.plan["tree_configuration"],progress=progress)
        self.mixed = self.tree.mixed
        self.out = _path(self.root,self.plan["output"])
        self.config_sha = sha256(self.config_path)
        validate_program(self.plan["composition"])
        required = {member_name(f,s,state) for f in self.mixed.plan["families"]
            for s in self.mixed.plan["seeds"] for state in ("S","F")}
        required |= {f"{p}|{state}" for p in self.tree.runtime.programs for state in ("S","F")}
        required.add("B")
        if set(self.plan["composition"]["inputs"]) != required:
            raise ValueError("Full fusion must declare every neural and tree member plus historical B")
        available = set(self.plan["composition"]["inputs"]) | {n["name"] for n in self.plan["composition"]["nodes"]}
        if (not self.plan["menus"] or set(self.plan["menus"]) & available
                or not set(self.plan["report_outputs"]) <= set(self.plan["composition"]["outputs"])
                or not self.plan["report_outputs"]):
            raise ValueError("Declare distinct selections and available reporting outputs")
        for name,menu in self.plan["menus"].items():
            if not name or not menu or len(menu) != len(set(menu)) or not set(menu) <= set(self.plan["composition"]["outputs"]):
                raise ValueError("A fusion menu contains duplicates or unknown forecasts")
        receipt = str((self.out/"early-ready.json").relative_to(self.root))
        if receipt not in self.mixed.plan["external_early_gates"].values():
            raise ValueError("Complete fusion choices must be mandatory in the common seal")
        self.sources = unique_records(self.plan["sources"] + self.tree.sources +
                                     [source_record(self.config_path,self.root)])
        for record in self.sources:
            _path(self.root,record["path"])
        verify_records(self.sources,self.root)
        self.progress,self.guard = progress,None

    @contextmanager
    def running(self, action, *, later=False):
        self.mixed._initialize()
        if not later and (self.mixed.out/"joint-freeze.json").exists():
            raise ValueError("Complete-system selection is closed after the common seal")
        self.out.mkdir(parents=True,exist_ok=True)
        self.guard = ExecutionGuard(self.mixed.budget,self.root)
        before = time.monotonic()
        try:
            yield
            verify_records(self.sources,self.root)
            self.guard.check()
            if self.progress:
                self.progress(dict(action=action,seconds=time.monotonic()-before,fusion_completed=True))
        except BaseException as exc:
            write_json(self.out/"failures"/f"{time.time_ns()}-{action}.json",dict(created_utc=timestamp(),
                error=repr(exc),action=action,partial_outputs_preserved=True))
            raise
        finally:
            self.guard.close()

    def _neural_members(self, phase):
        members,sources,identities = {},[],[]
        for family in self.mixed.plan["families"]:
            for seed in self.mixed.plan["seeds"] if phase != "selection" else (None,):
                folder = (self.mixed.out/"selection"/family if phase == "selection" else
                          self.mixed.out/"development"/member_name(family,seed))
                report = self.mixed._report(folder)
                if report["family"] != family or (seed is not None and report["seed"] != seed):
                    raise ValueError("A neural prediction has the wrong family or seed")
                key = "member_predictions" if phase == "selection" else "prediction"
                values = load_npz(_path(self.root,report[key]["path"]))
                identities.append({key:values.pop(key) for key in IDENTITY})
                if phase == "selection":
                    expected = {member_name(family,s,state) for s in self.mixed.plan["seeds"] for state in ("S","F")}
                    if set(values) != expected or report["later_values_loaded"]:
                        raise ValueError("Incomplete or later-derived selection members")
                    members.update(values)
                else:
                    members[member_name(family,seed)] = values["S"]
                    members[member_name(family,seed,"F")] = values["frozen"]
                sources += [source_record(folder/"report.json",self.root),*report["outputs"]]
        return members,unique_records(sources),identities

    def _neural_refits(self):
        sources = []
        for family in self.mixed.plan["families"]:
            chosen = self.mixed._report(self.mixed.out/"selection"/family)["model_choice"]
            for seed in self.mixed.plan["seeds"]:
                folder = self.mixed._refit_folder(family,seed)
                fitted = self.mixed._report(folder)
                if (fitted["phase"] != "refit" or fitted["family"] != family or fitted["seed"] != seed
                        or fitted["recipe"] != chosen["recipe"] or fitted["completed_epochs"] != chosen["epoch"]
                        or np.datetime64(fitted["latest_fit_maturity"],"D") >
                        np.datetime64(self.mixed.plan["later_calendar"]["issue_start"],"D")):
                    raise ValueError("Complete fusion requires every matching mature neural refit")
                sources += [source_record(folder/"report.json",self.root),*fitted["outputs"]]
        for family,seed in self.mixed.plan["refit_repeats"].items():
            folder = self.mixed._refit_folder(family,seed,True)
            repeated = self.mixed._report(folder)
            proof = read_json(folder/"repeat-verification.json")
            if proof["configuration_sha256"] != self.mixed.config_sha or not proof["full_state_and_curve_exact"]:
                raise ValueError("Complete the declared neural refit repeats first")
            verify_records([proof["original"],proof["repeated"]],self.root)
            sources += [*repeated["outputs"],source_record(folder/"repeat-verification.json",self.root)]
        return unique_records(sources)

    def _tree_members(self, phase):
        folder = self.tree.out/("selection" if phase == "selection" else "development")
        report = self.tree._report(folder)
        values = load_npz(_path(self.root,report["member_predictions"]["path"]))
        identities = {key:values[key] for key in IDENTITY}
        members = {f"{p}|{state}":values[f"{p}|{state}"]
                   for p in self.tree.runtime.programs for state in ("S","F")}
        return members,[source_record(folder/"report.json",self.root),*report["outputs"]],identities

    @staticmethod
    def _aligned(ds, identities):
        for identity in identities:
            for key in IDENTITY:
                np.testing.assert_array_equal(identity[key],ds[key])

    def select(self):
        with self.running("select"):
            refits = self._neural_refits()
            self.tree.verify_early()
            ready_path = self.tree.out/"early-ready.json"
            ready = read_json(ready_path)
            if (ready.get("status") != "completed" or ready.get("configuration_sha256") != self.tree.config_sha
                    or ready.get("mixed_configuration_sha256") != self.mixed.config_sha
                    or ready.get("later_values_loaded") is not False):
                raise ValueError("Complete and freeze all tree fits before fusion selection")
            verify_records(ready["outputs"],self.root)
            members,neural_sources,identities = self._neural_members("selection")
            trees,tree_sources,tree_identity = self._tree_members("selection")
            members.update(trees)
            bundle = PreparedInputBundle(self.root,self.mixed.early_spec)
            ds,_,issued,_ = bundle.grid("selection")
            self._aligned(ds,[*identities,tree_identity])
            members["B"] = np.where(issued,ds["base"],np.nan)
            folder = self.out/"selection"
            folder.mkdir(parents=True,exist_ok=False)
            points = compose_points(self.plan["composition"],members,issued_mask=issued,guard=self.guard)
            choices = select_by_lead(ds,points,self.plan["menus"],issued_mask=issued,
                calendar=self.mixed.plan["selection_calendar"],basin_count=len(bundle.sites),
                minimum_per_basin=self.mixed.plan["minimum_per_basin"],guard=self.guard)
            program = deepcopy(self.plan["composition"])
            for name,selected in choices["selected"].items():
                program["nodes"].append(dict(name=name,op="by_lead",inputs=selected))
                program["outputs"].append(name)
            program = prune_program(program,[*self.plan["report_outputs"],*self.plan["menus"]])
            report_points = compose_points(program,members,issued_mask=issued,guard=self.guard)
            write_json(folder/"choices.json",choices)
            save_npz(folder/"points.npz",**report_points,**{key:ds[key] for key in IDENTITY})
            sources = unique_records(self.sources+refits+neural_sources+tree_sources+
                ready["outputs"]+[source_record(ready_path,self.root)]+
                [source_record(folder/name,self.root) for name in ("choices.json","points.npz")])
            lock = freeze_program(program,sources=sources,
                training_mature_through=self.mixed.early_spec["training"]["phases"]["selection"]["mature_through"],
                selection_mature_through=self.mixed.plan["selection_calendar"]["mature_through"])
            require_program_available(lock,source_root=self.root,first_issue=self.mixed.plan["later_calendar"]["issue_start"])
            write_json(folder/"program-lock.json",lock)
            value = dict(created_utc=timestamp(),status="completed",configuration_sha256=self.config_sha,
                mixed_configuration_sha256=self.mixed.config_sha,later_values_loaded=False,
                selections=choices["selected"],program_sha256=lock["program_sha256"],
                declared_candidates=len(self.plan["composition"]["outputs"]),
                reported_systems=len(program["outputs"]),resources=self.guard.check(),
                outputs=unique_records(sources+[source_record(folder/"program-lock.json",self.root)]))
            write_json(self.out/"early-ready.json",value)
            return value

    def evaluate(self, later_bundle):
        self.mixed.require_later(later_bundle)
        with self.running("evaluate",later=True):
            lock = read_json(self.out/"selection/program-lock.json")
            require_program_available(lock,source_root=self.root,first_issue=self.mixed.plan["later_calendar"]["issue_start"])
            members,sources,identities = self._neural_members("development")
            trees,tree_sources,tree_identity = self._tree_members("development")
            members.update(trees)
            sources += tree_sources
            for family,seed in self.mixed.plan["refit_repeats"].items():
                folder = self.mixed.out/"repeat-development"/member_name(family,seed)
                self.mixed._report(folder)
                proof = read_json(folder/"repeat-verification.json")
                if (proof["configuration_sha256"] != self.mixed.config_sha
                        or not proof["predictions_states_and_traces_exact"]):
                    raise ValueError("Complete the declared neural feedback repeats before scoring")
                sources.append(source_record(folder/"repeat-verification.json",self.root))
            if self.tree.plan["repeat_prediction"]:
                folder = self.tree.out/"repeat-development"
                self.tree._report(folder)
                proof = read_json(folder/"repeat-verification.json")
                if (proof["configuration_sha256"] != self.tree.config_sha
                        or not proof["predictions_states_and_contracts_exact"]):
                    raise ValueError("Complete the declared tree feedback repeat before scoring")
                verify_records([proof["original"],proof["repeated"]],self.root)
                sources.append(source_record(folder/"repeat-verification.json",self.root))
            folder = self.out/"evaluation"
            folder.mkdir(parents=True,exist_ok=False)
            sources = unique_records(sources)
            write_json(folder/"predictions-sealed.json",dict(created_utc=timestamp(),sources=sources,
                configuration_sha256=self.config_sha,selection_changed=False))
            later = read_json(_path(self.root,later_bundle))
            ds,_,issued,_ = PreparedInputBundle(self.root,later).grid("development")
            self._aligned(ds,[*identities,tree_identity])
            members["B"] = np.where(issued,ds["base"],np.nan)
            points = compose_points(lock["program"],members,issued_mask=issued,guard=self.guard)
            save_npz(folder/"points.npz",**points,**{key:ds[key] for key in IDENTITY})
            write_json(folder/"scores.json",{name:self.mixed._score(ds,p,"development") for name,p in points.items()})
            value = dict(created_utc=timestamp(),status="completed",configuration_sha256=self.config_sha,
                mixed_configuration_sha256=self.mixed.config_sha,role=self.mixed.plan["role"],
                systems=len(points),rows=len(ds["issue"]),resources=self.guard.check(),
                outputs=[source_record(p,self.root) for p in sorted(folder.iterdir()) if p.is_file()])
            write_json(folder/"report.json",value)
            return value


def main():
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",required=True)
    parser.add_argument("--configuration",required=True)
    parser.add_argument("--action",required=True,choices=("select","evaluate"))
    parser.add_argument("--later-bundle")
    args = parser.parse_args()
    study = FusionStudy(args.source_root,args.configuration)
    with threadpool_limits(limits=study.mixed.budget.threads):
        study.select() if args.action == "select" else study.evaluate(args.later_bundle)


if __name__ == "__main__":
    main()
