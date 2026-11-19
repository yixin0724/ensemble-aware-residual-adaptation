"""Explicit new-cohort identity over the verified public input operators.

Only the initializer and extra release gate differ from retained-data rebuilding.
New sites are never presented to the reproduction initializer under a false role.
No actual new-basin data have been read by creating this implementation.
"""
from copy import deepcopy
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from runoff_response.io import read_json, sha256, source_record, verify_records
from runoff_response.paper_inputs import PaperInputs
from runoff_response.prepared_point_program import require_program_available
from runoff_response.retained_fusion_inputs import (
    ACTIONS, CALENDARS, CONTRACT, RetainedFusionInputs, local_path,
)

FORMAT = "background_risk_confirmation_inputs_v1"
ROLE = "reserved_basin_confirmation"
GATES = {"tree", "full_fusion", "background_adaptation"}


def validate_cohort(reservation, cohort):
    if (reservation.get("status") != "static_confirmation_cohort_reserved"
            or reservation.get("numeric_observations_read") is not False
            or reservation.get("model_scores_used") is not False
            or cohort.get("format") != "background_risk_effective_cohort_v1"
            or cohort.get("post_numeric_replacements") is not False
            or cohort.get("later_values_used") is not False):
        raise ValueError("Declare an actual static reservation and its early-only cohort identity")
    reserved, sites = reservation["sites"], cohort["sites"]
    excluded = [item["site"] for item in cohort["exclusions"]]
    if (len(set(reserved)) != len(reserved) or len(set(sites)) != len(sites)
            or len(set(excluded)) != len(excluded) or set(sites) & set(excluded)
            or set(sites) | set(excluded) != set(reserved)
            or sites != [site for site in reserved if site not in excluded] or len(sites) < 2):
        raise ValueError("Preserve reserved order and explicitly account for every site without replacement")
    allowed = {"raw_support", "history_support", "regional_support", "independent_selection_support"}
    if any(item.get("reason") not in allowed or not item.get("evidence") for item in cohort["exclusions"]):
        raise ValueError("Any exclusion needs named early support evidence, never an accuracy result")
    return sites


class BackgroundRiskConfirmationInputs(RetainedFusionInputs):
    def __init__(self, source_root, configuration, raw_root, *, progress=print):
        self.root, self.raw_root = Path(source_root).resolve(), Path(raw_root).resolve()
        self.configuration = local_path(self.root, configuration)
        self.plan = read_json(self.configuration)
        expected = {"format", "role", "contract", "calendars", "sources_manifest", "input_settings",
                    "output", "sources", "scientific_design", "reservation", "effective_cohort"}
        if (set(self.plan) != expected or self.plan["format"] != FORMAT or self.plan["role"] != ROLE
                or self.plan["contract"] != CONTRACT or self.plan["calendars"] != CALENDARS):
            raise ValueError("Use the explicit new-cohort confirmation contract, not a reproduction or test role")
        self.design_path = self.checked(self.plan["scientific_design"])
        self.reservation_path = self.checked(self.plan["reservation"])
        self.cohort_path = self.checked(self.plan["effective_cohort"])
        self.design = read_json(self.design_path)
        reservation, cohort = read_json(self.reservation_path), read_json(self.cohort_path)
        if (self.design.get("format") != "background_risk_confirmation_scientific_design_v1"
                or self.design.get("status") != "frozen"
                or self.design.get("later_values_require_common_seal") is not True
                or set(self.design.get("required_external_early_gates", [])) != GATES
                or not self.design.get("adaptation_condition_ids")):
            raise ValueError("Freeze the actual scientific programme and all required early gates first")
        self.expected_sites = validate_cohort(reservation, cohort)
        for item in cohort["exclusions"]:
            self.checked(item["evidence"])
        if cohort.get("reservation") != self.plan["reservation"]:
            raise ValueError("The effective cohort belongs to another static reservation")
        self.sources_path = self.checked(self.plan["sources_manifest"])
        self.settings_path = self.checked(self.plan["input_settings"])
        for record in self.plan["sources"]:
            self.checked(record)
        self.out = local_path(self.root, self.plan["output"])
        self.code = CODE
        required = [source_record(path, self.root) for path in (
            Path(__file__), CODE / "src/runoff_response/retained_fusion_inputs.py",
            CODE / "src/runoff_response/paper_inputs.py", CODE / "scripts/rebuild_historical.py",
            self.design_path, self.reservation_path, self.cohort_path)]
        if any(record not in self.plan["sources"] for record in required):
            raise ValueError("Bind the new identity, common input workers, design and complete cohort evidence")
        if self.out == self.root or self.out.is_relative_to(self.code) or self.code.is_relative_to(self.out):
            raise ValueError("Keep new outputs separate from the source package")
        self.early, self.supplement_root = self.out / "early", self.out / "supplement-2006-2008"
        self.training, self.scales, self.grids = (self.out / name for name in
            ("mature-training", "auxiliary-scales", "independent-grid"))
        self.api = PaperInputs(self.sources_path, self.raw_root, self.settings_path, self.early)
        self.sites, self.budget, self.progress = self.api.sites, self.api.budget, progress
        if self.sites != self.expected_sites:
            raise ValueError("Raw sources do not preserve the declared effective cohort")
        raw = self.api.sources
        raw_files = [entry[key] for entry in raw["entries"] for key in ("flow", "forcing")]
        raw_files += [raw["weather"][key] for key in ("metadata", "coordinate_audit")]
        protected = [self.configuration, self.sources_path, self.settings_path, self.design_path,
            self.reservation_path, self.cohort_path, local_path(self.raw_root, raw["weather"]["cache"])]
        protected += [local_path(self.raw_root, record["path"]) for record in raw_files]
        if any(p == self.out or p.is_relative_to(self.out) or self.out.is_relative_to(p) for p in protected):
            raise ValueError("A confirmation output overlaps an input or its source cache")
        self.config_sha = sha256(self.configuration)

    def identity(self):
        return dict(**super().identity(), scientific_design_sha256=sha256(self.design_path),
            reservation_sha256=sha256(self.reservation_path), effective_cohort_sha256=sha256(self.cohort_path))

    def inspect(self):
        return dict(status="configuration_inspected", role=ROLE, sites=self.sites,
            output=str(self.out), raw_root=str(self.raw_root), contract=deepcopy(CONTRACT),
            calendars=deepcopy(CALENDARS), actions=list(ACTIONS), budget=self.budget.as_dict(),
            numerical_values_loaded=False, output_initialized=False, new_confirmation_performed=False,
            required_external_early_gates=sorted(GATES))

    def require_later(self, mixed_configuration, neural_output):
        if mixed_configuration is None or neural_output is None:
            raise ValueError("Later raw values require the new common seal and background-adaptation gate")
        mixed_path = local_path(self.root, mixed_configuration)
        mixed = read_json(mixed_path)
        if set(mixed.get("external_early_gates", {})) != GATES:
            raise ValueError("The common seal must also require background adaptation and final ordinary selection")
        release = super().require_later(mixed_configuration, neural_output)
        gate_path = local_path(self.root, mixed["external_early_gates"]["background_adaptation"])
        gate = read_json(gate_path)
        if (gate.get("scientific_design_sha256") != sha256(self.design_path)
                or gate.get("reservation_sha256") != sha256(self.reservation_path)
                or gate.get("effective_cohort_sha256") != sha256(self.cohort_path)
                or gate.get("new_confirmation_programme_complete") is not True
                or gate.get("refit_and_repeat_complete") is not True
                or gate.get("effective_sites") != self.sites
                or gate.get("condition_ids") != self.design["adaptation_condition_ids"]):
            raise ValueError("The added early programme is incomplete or belongs to another design/cohort")
        require_program_available(gate["program_lock"], source_root=self.root,
                                  first_issue=CALENDARS["development"]["issue_start"])
        return release
