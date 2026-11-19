"""Rebuild the fixed 60-basin study with an explicit used-data evidence role.

The input arithmetic and common-seal checks are inherited from the frozen
implementation. Only identity initialization and the historical child-worker
resource wrapper differ. No old prepared array or clock is read implicitly.
"""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.io import read_json, sha256, source_record, verify_records, write_json, timestamp
from runoff_response.paper_inputs import PaperInputs
from runoff_response.retained_fusion_inputs import ACTIONS, CALENDARS, CONTRACT, local_path
from background_risk_confirmation_inputs_v1 import BackgroundRiskConfirmationInputs, validate_cohort, GATES

FORMAT = "background_risk_reproduction_inputs_v1"
ROLE = "reproduction_of_used_data"


class ReproductionPaperInputs(PaperInputs):
    def __init__(self, *args, memory_policy, **kwargs):
        super().__init__(*args, **kwargs)
        if memory_policy not in ("enforce", "observe_only"):
            raise ValueError("Declare the historical child-worker memory policy")
        self.memory_policy = memory_policy

    def rebuild_history(self, code_root):
        raw = self.raw_manifest()
        worker = Path(code_root).resolve() / 'research/background_risk_reproduction_history_v1.py'
        if not worker.is_file():
            raise ValueError('Supply the source package containing scripts/rebuild_historical.py')
        entries = {r['site']: r for r in raw['entries']}
        files = []
        for site in raw['sites']:
            panel = entries[site]['panel']
            verify_records([panel], self.output)
            for h in (3, 9):
                out = self.output / f'history/{site}-h{h}'
                log = self.output / f'logs/history-{site}-h{h}.log'
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open('x') as stream:
                    subprocess.run([sys.executable, '-B', str(worker), '--panel', str(self.output/panel['path']),
                        '--site', site, '--horizon', str(h), '--output', str(out),
                        '--expected-panel-sha256', panel['sha256'], '--memory-policy', self.memory_policy], cwd=self.output,
                        stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=330)
                files.append(source_record(out/'report.json', self.output))
                print(dict(stage='historical_rebuilding', site=site, horizon=h), flush=True)
        result = dict(created_utc=timestamp(), status='completed', reports=files,
                      worker_sha256=sha256(worker), memory_policy=self.memory_policy,
                      original_numeric_worker_sha256=sha256(Path(code_root) / "scripts/rebuild_historical.py"),
                      **self.identity())
        write_json(self.output/'history-complete.json', result)
        return result


class BackgroundRiskReproductionInputs(BackgroundRiskConfirmationInputs):
    def __init__(self, source_root, configuration, raw_root, *, progress=print):
        self.root, self.raw_root = Path(source_root).resolve(), Path(raw_root).resolve()
        self.configuration = local_path(self.root, configuration)
        self.plan = read_json(self.configuration)
        expected = {"format", "role", "contract", "calendars", "sources_manifest", "input_settings",
                    "output", "sources", "scientific_design", "reservation", "effective_cohort", "memory_policy"}
        if (set(self.plan) != expected or self.plan["format"] != FORMAT or self.plan["role"] != ROLE
                or self.plan["contract"] != CONTRACT or self.plan["calendars"] != CALENDARS):
            raise ValueError("Use the explicit 60-basin used-data reproduction contract")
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
        if len(self.expected_sites) != 60 or self.plan["memory_policy"] not in ("enforce", "observe_only"):
            raise ValueError("Reproduce exactly the retained 60 basins under an explicit resource policy")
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
            self.design_path, self.reservation_path, self.cohort_path,
            CODE / "research/background_risk_reproduction_history_v1.py",
            CODE / "research/background_risk_reproduction_resources_v1.py")]
        if any(record not in self.plan["sources"] for record in required):
            raise ValueError("Bind the new identity, common input workers, design and complete cohort evidence")
        if self.out == self.root or self.out.is_relative_to(self.code) or self.code.is_relative_to(self.out):
            raise ValueError("Keep new outputs separate from the source package")
        self.early, self.supplement_root = self.out / "early", self.out / "supplement-2006-2008"
        self.training, self.scales, self.grids = (self.out / name for name in
            ("mature-training", "auxiliary-scales", "independent-grid"))
        self.api = ReproductionPaperInputs(self.sources_path, self.raw_root, self.settings_path, self.early,
            memory_policy=self.plan["memory_policy"])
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
        return dict(**super().identity(), independent_confirmation=False)

    def inspect(self):
        return dict(status="configuration_inspected", role=ROLE, sites=self.sites,
            output=str(self.out), raw_root=str(self.raw_root), contract=deepcopy(CONTRACT),
            calendars=deepcopy(CALENDARS), actions=list(ACTIONS), budget=self.budget.as_dict(),
            numerical_values_loaded=False, output_initialized=False,
            independent_confirmation=False, full_reproduction_performed=False,
            memory_policy=self.plan["memory_policy"], required_external_early_gates=sorted(GATES))
