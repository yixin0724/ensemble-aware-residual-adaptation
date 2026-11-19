"""Declare the full base and background programme without opening observations."""
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.retained_fusion_program import stage_plan
from background_risk_confirmation_program_v3 import adaptation_conditions

GROUPS = ("C_full", "C_isolated_matched", "C_isolated_selected", "C_rho0_matched", "R_adapted", "Z_adapted")


def background_jobs(seeds, output):
    """Separate early completion from the observations it permits to be read."""
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Retain three distinct ordered scientific seeds")
    output = output.rstrip("/")
    early, later = [], []

    def job(action, receipt, *, later_stage=False, **fields):
        value = dict(kind="background", action=action, receipt=output+"/"+receipt,
            folder=output, recoverable=action in ("fit", "refit"), **fields)
        (later if later_stage else early).append(value)

    job("prepare", "prepared/train.json", phase="train")
    for condition in adaptation_conditions():
        job("fit", "conditions/"+condition["name"]+"/report.json", condition=condition["name"])
    job("select", "selection/report.json")
    job("bias", "bias/train.json", phase="train")
    for group in GROUPS:
        for seed in seeds:
            job("feedback", f"feedback/selection/{group}/s{seed}.json", phase="selection", group=group, seed=seed)
    job("prepare", "prepared/refit.json", phase="refit")
    for group in GROUPS:
        job("refit", f"refits/{group}/report.json", group=group)
    job("refit", "refits/C_full_repeat/report.json", group="C_full", repeat=True)
    job("bias", "bias/refit.json", phase="refit")
    job("seal", "early-ready.json")
    for group in GROUPS:
        for seed in seeds:
            job("feedback", f"feedback/development/{group}/s{seed}.json", later_stage=True,
                phase="development", group=group, seed=seed)
    for seed in seeds:
        job("feedback", f"feedback/development/C_full_repeat/s{seed}.json", later_stage=True,
            phase="development", group="C_full", seed=seed, repeat=True)
    job("evaluate", "evaluation/report.json", later_stage=True)
    return early, later


def build_jobs(base_scientific, input_output, program_output):
    base = stage_plan(base_scientific, input_output, program_output)
    early, later = background_jobs(base_scientific["seeds"], program_output.rstrip("/")+"/background")
    result = []
    for job in base:
        if job["kind"] == "neural" and job["action"] == "seal":
            result.extend(early)
        if job["kind"] == "analysis":
            result.extend(later)
            job = dict(job, action="background-statistics")
        result.append(job)
    validate_jobs(result, base_scientific["seeds"])
    return result


def validate_jobs(jobs, seeds):
    receipts = [job["receipt"] for job in jobs]
    if len(receipts) != len(set(receipts)):
        raise ValueError("Every actual stage needs a distinct completion receipt")
    common = [i for i, j in enumerate(jobs) if j["kind"] == "neural" and j["action"] == "seal"]
    if len(common) != 1:
        raise ValueError("One common seal must gate every later operation")
    early, late = jobs[:common[0]], jobs[common[0]+1:]
    if any(j.get("phase") == "development" or j["action"] in ("development-grid", "later-bundle", "predict", "repeat-predict") for j in early):
        raise ValueError("No later operation may precede the common seal")
    if any(j["kind"] == "background" and j["action"] in ("prepare", "fit", "select", "refit", "bias", "seal") for j in late):
        raise ValueError("Every new fitting/selection stage must precede the common seal")
    bg = [j for j in early if j["kind"] == "background"]
    if [j["condition"] for j in bg if j["action"] == "fit"] != [c["name"] for c in adaptation_conditions()]:
        raise ValueError("All declared adaptation conditions must finish before the common seal")
    if not bg or bg[-1]["action"] != "seal":
        raise ValueError("The added background gate must finish after the new early programme")
    required_members = {(group, seed) for group in GROUPS for seed in seeds}
    actual_members = {(j.get("group"), j.get("seed")) for j in bg if j["action"] == "feedback"}
    if actual_members != required_members:
        raise ValueError("Every selected background group needs complete early member feedback")
    repeated = [j for j in bg if j["action"] == "refit" and j.get("repeat")]
    if len(repeated) != 1 or repeated[0]["group"] != "C_full":
        raise ValueError("Repeat the entire main C refit group before release")
    refitted = [j.get("group") for j in bg if j["action"] == "refit" and not j.get("repeat")]
    if refitted != list(GROUPS):
        raise ValueError("Refit every declared exported group before release")
    late_repeat = [j["seed"] for j in late if j["kind"] == "background" and j.get("repeat")]
    if late_repeat != list(seeds):
        raise ValueError("Repeat every main C member's mature feedback before scoring")
    if jobs[-1]["kind"] != "analysis" or jobs[-1]["action"] != "background-statistics":
        raise ValueError("Use the new complete-cohort statistical entry after prediction completion")
    return dict(total_stages=len(jobs), early_background=len(bg),
        later_background=sum(j["kind"] == "background" for j in late),
        common_seal_index=common[0]+1, all_later_after_common_seal=True)
