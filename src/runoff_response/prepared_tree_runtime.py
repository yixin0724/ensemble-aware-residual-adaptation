"""Explicit prepared-input access to the existing weather-driven HGB controls.

The numerical feature, target, boosting and delayed-calibration kernels remain
in their original modules. This adapter neither authorizes later data nor
chooses the study's comparisons. A common study controller must do that.
"""
from dataclasses import dataclass
import pickle

import numpy as np

from . import component_tree as tree
from .independent_feedback import calibrate
from .io import sha256
from .occurrence_adaptation import AdaptationSpec
from .prepared_input_bundle import PreparedInputBundle
from .prepared_point_program import mature_score_mask, select_by_lead
from .prepared_residual_runtime import joint_basin_score


@dataclass
class PreparedTreeBatch:
    phase: str
    lead: int
    role: str
    dataset: dict
    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    feature_names: list

    @property
    def latest_fit_maturity(self):
        return str((self.dataset["target_date"] + np.timedelta64(2, "D")).max())


class PreparedTreeRuntime:
    def __init__(self, bundle, programs):
        if not isinstance(bundle, PreparedInputBundle):
            raise TypeError("Provide an explicit prepared input bundle")
        self.bundle = bundle
        self.programs = tuple(programs)
        if (not self.programs or len(set(self.programs)) != len(self.programs)
                or not set(self.programs) <= set(tree.PROGRAMS)):
            raise ValueError("Declare distinct supported tree programs")

    def role_stages(self, menus):
        if set(menus) != set(self.programs):
            raise ValueError("Declare the complete tree iteration menus")
        for program, stages in menus.items():
            if (not stages or sorted(set(stages)) != list(stages)
                    or not set(stages) <= set(tree.program_stages(program))):
                raise ValueError("Tree iterations must belong to the established numerical program")
        return {role:tuple(sorted({requirements[role]
            for program in self.programs for count in menus[program]
            if role in (requirements := tree.requirements(program, count))}))
            for role in tree.ROLES
            if any(role in tree.requirements(program, menus[program][0]) for program in self.programs)}

    def prepare(self, phase, lead, role, *, indices=None):
        if phase not in ("train", "refit") or lead not in (1, 7) or role not in tree.ROLES:
            raise ValueError("A tree fit needs a declared early phase, role and lead")
        ds = self.bundle.paired(phase)
        scales = self.bundle.scales_for(phase, ds)
        bank = self.bundle.training_bank()
        if indices is not None:
            indices = np.asarray(indices)
            if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                    or len(np.unique(indices)) != len(indices) or indices.min() < 0
                    or indices.max() >= len(ds["issue"])):
                raise ValueError("Use a distinct, in-range fitting subset")
            n = len(ds["issue"])
            ds = {k:v[indices] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v for k,v in ds.items()}
            scales = scales[indices]
        j = (1, 7).index(lead)
        x, names = tree.features(ds, bank, scales, j)
        target = tree.targets(ds, scales, j)
        x, y, weight = tree.training_view(x, target, ds["weight"], role)
        return PreparedTreeBatch(phase, lead, role, ds, x, y, weight, names)

    @staticmethod
    def fit(prepared, iterations, *, guard=None):
        if not isinstance(prepared, PreparedTreeBatch):
            raise TypeError("Fit an explicitly prepared tree batch")
        model = tree.build(prepared.role, iterations)
        if guard is not None:
            guard.begin_training()
        model.fit(prepared.x, prepared.y, sample_weight=prepared.weight)
        if guard is not None:
            guard.end_training()
        return model

    def grid_outputs(self, phase, model_records, stages_by_lead, *, guard=None):
        """Load only the declared phase and verify every selected fitted prefix."""
        if phase not in self.bundle.spec.get("grids", {}):
            raise ValueError("The input bundle has not declared this prediction phase")
        if set(stages_by_lead) != {"1", "7"}:
            raise ValueError("Declare both independently issued leads")
        expected = {f"{role}_d{lead}" for lead, stages in stages_by_lead.items() for role in stages}
        if set(model_records) != expected:
            raise ValueError("Provide exactly the required role/lead models")
        ds, bank, mask, days = self.bundle.grid(phase)
        output = {}
        for j, lead in enumerate((1, 7)):
            x, names = tree.features(ds, bank, ds["scale_info"], j)
            for role, stages in stages_by_lead[str(lead)].items():
                record = model_records[f"{role}_d{lead}"]
                if (record["role"] != role or record["lead"] != lead or record["input_features"] != names
                        or np.datetime64(record["latest_fit_maturity"], "D") > ds["issue"].min()
                        or record["fit_phase"] != ("train" if phase == "selection" else "refit")):
                    raise ValueError("Tree fit identity, features or maturity differs")
                source = record["model"]
                path = self.bundle._path(source["path"])
                if sha256(path) != source["sha256"]:
                    raise ValueError("Frozen tree model changed")
                # These are local, hash-bound models from this research program.
                with path.open("rb") as stream:
                    model = pickle.load(stream)
                for count in stages:
                    if tree.prefix_state(model, count) != record["prefixes"][str(count)]:
                        raise ValueError("Tree prefix does not match its frozen record")
                output[role, lead] = tree.staged_outputs(model, x, stages, role)
                if guard is not None:
                    guard.check()
        return ds, mask, days, output

    def choose_iterations(self, ds, raw, menus, *, calendar, minimum_per_basin):
        self.role_stages(menus)
        mask = mature_score_mask(ds, ds["input_available"], **calendar)
        choices = {}
        for j, lead in enumerate((1, 7)):
            choices[str(lead)] = {}
            for program in self.programs:
                scores = []
                for count in menus[program]:
                    fields = {role:raw[role,lead][n] for role,n in tree.requirements(program,count).items()}
                    point = ds["base"].copy()
                    point[:,j] = tree.decode(program, fields, ds, ds["scale_info"], j)
                    score = joint_basin_score(ds, point, mask, minimum_per_basin=minimum_per_basin)["by_lead"][j]
                    scores.append(dict(iteration=count, score=score))
                best = min(scores, key=lambda row:(row["score"],row["iteration"]))
                choices[str(lead)][program] = dict(best, menu=scores)
        return choices

    def decode_points(self, ds, raw, choices):
        if (set(choices) != {"1", "7"}
                or any(set(choices[str(lead)]) != set(self.programs) for lead in (1, 7))):
            raise ValueError("Give one frozen iteration for every program and lead")
        points = {program:np.full_like(ds["base"], np.nan) for program in self.programs}
        for j, lead in enumerate((1, 7)):
            for program in self.programs:
                count = choices[str(lead)][program]["iteration"]
                fields = {role:raw[role,lead][n] for role,n in tree.requirements(program,count).items()}
                point = tree.decode(program, fields, ds, ds["scale_info"], j)
                point[~ds["input_available"][:,j]] = np.nan
                points[program][:,j] = point
        return points


def calibrate_tree_points(ds, points, calibrations, *, issued_mask, event_days,
                          frozen_choices=None, selection_calendar=None,
                          minimum_per_basin=20, guard=None):
    """Retain F/K/A order, or another explicitly declared calibration menu."""
    if (frozen_choices is None) == (selection_calendar is None):
        raise ValueError("Either select with early labels or apply frozen choices")
    if (not calibrations or any(k in ("F", "S") for k in calibrations)
            or any(not isinstance(v, AdaptationSpec) for v in calibrations.values())):
        raise ValueError("Declare calibrated alternatives without shadowing F or S")
    if frozen_choices is not None and set(frozen_choices) != set(points):
        raise ValueError("Frozen calibration choices must cover all tree programs")
    results, states, contracts, choices, scores = {}, {}, {}, {}, {}
    for program, point in points.items():
        values = {"F":point}
        for name, spec in calibrations.items():
            calibrated = calibrate(ds, point, spec, issued_mask=issued_mask,
                event_days=event_days, guard=guard)
            values[name] = calibrated["prediction"]
            states[program,name] = calibrated["final_state"]
            contracts[program,name] = {
                k:v for k,v in calibrated.items() if k not in ("prediction", "final_state", "trace", "multiplier", "support_at_issue")}
        if frozen_choices is None:
            selection = select_by_lead(ds, values, {program:list(values)}, issued_mask=issued_mask,
                calendar=selection_calendar, basin_count=len(np.unique(ds["site_index"])),
                minimum_per_basin=minimum_per_basin, guard=guard)
            choices[program], scores[program] = selection["selected"][program], selection["scores"]
        else:
            choices[program] = frozen_choices[program]
            if len(choices[program]) != 2 or not set(choices[program]) <= set(values):
                raise ValueError("Unknown frozen calibration state")
        values["S"] = np.column_stack([values[choices[program][j]][:,j] for j in (0,1)])
        results.update({f"{program}|{name}":value for name,value in values.items()})
    return dict(points=results, states=states, contracts=contracts,
                choices=choices, scores=scores)
