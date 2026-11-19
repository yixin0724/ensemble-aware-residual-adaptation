"""Replay the frozen background method without claiming new confirmation.

Numerical preparation, fits, selection, feedback, bias controls and evaluation
are inherited unchanged. Initialization, evidence metadata and the additional
input-release check use the explicit reproduction contract.
"""
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.execution import ExecutionBudget
from runoff_response.io import read_json, sha256
from runoff_response.prepared_fusion_study import FusionStudy
from runoff_response.retained_fusion_inputs import local_path
from prepare_fixed_background_continuation_v1 import Sources
from background_risk_reproduction_inputs_v1 import BackgroundRiskReproductionInputs
import background_risk_confirmation_metric_v1 as metric
import background_risk_confirmation_program_v3 as programme
from background_risk_confirmation_study_v2 import (
    BackgroundRiskStudy as FrozenBackgroundRiskStudy, FORMAT,
)


class BackgroundRiskReproductionStudy(FrozenBackgroundRiskStudy):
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
        if self.role != "reproduction_of_used_data":
            raise ValueError("This entry only reproduces already evaluated data")
        self.sources = Sources(self.root)
        self.sources.add(self.config_path)
        for record in self.plan["sources"]:
            self.sources.add(record["path"], record)
        self.design = self.read_bound(self.plan["scientific_design"])
        self.reservation = self.read_bound(self.plan["reservation"])
        self.cohort = self.read_bound(self.plan["effective_cohort"])
        self.policy = self.read_bound(self.plan["metric_policy"])
        if self.policy.get("role") != self.role:
            raise ValueError("The metric and background study must share the explicit reproduction role")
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
        if self.role == "reproduction_of_used_data":
            if (self.maximum != 8 or self.plan["fitting_indices"] or self.plan["input_configuration"] is None
                    or self.design.get("status") != "frozen"
                    or self.design.get("format") != "background_risk_confirmation_scientific_design_v1"
                    or self.design.get("adaptation_condition_ids") != [c["name"] for c in programme.adaptation_conditions()]):
                raise ValueError("A full replay requires the entire frozen fitting programme")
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

    def _finish(self, path, **fields):
        if fields.get("independent_confirmation", False) is not False:
            raise ValueError("A replay cannot create independent confirmation evidence")
        fields["independent_confirmation"] = False
        return super()._finish(path, **fields)

    def require_later(self, bundle):
        inputs = BackgroundRiskReproductionInputs(self.root, self.plan["input_configuration"],
                                                  self.plan["raw_root"], progress=None)
        inputs.require_later(str(self.mixed.config_path.relative_to(self.root)),
                             str(self.mixed.out.relative_to(self.root)))
        return super().require_later(bundle)
