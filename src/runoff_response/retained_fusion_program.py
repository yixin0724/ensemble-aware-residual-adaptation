"""Build the retained numerical programme without inspecting forecast values."""
from copy import deepcopy

from . import component_tree as tree
from .prepared_mixed_study import member_name

FORMAT = "retained_fusion_reproduction_recipe_v1"


def model_families(scientific, sites, sequence_scalers):
    residual = deepcopy(scientific["residual_definitions_without_basin_ids"])
    residual["entity_film_huber"]["model"]["basin_ids"] = list(sites)
    direct = deepcopy(scientific["direct_definitions_without_learned_statistics"])
    direct["tide"]["model"].update(sequence_mean=sequence_scalers["mean"], sequence_std=sequence_scalers["std"])
    families = {}
    for name, definition in residual.items():
        families[name] = dict(runtime="residual", definition=definition,
            feedback_family=scientific["residual_feedback_families"][name],
            recipes=deepcopy(scientific["residual_recipes"]), epochs=list(scientific["residual_epochs"]),
            endpoint_epochs=list(scientific["residual_endpoint_epochs"]), stop_at_endpoint=True)
    for name, definition in direct.items():
        prefix = "tide" if name == "tide" else "lstm"
        families[name] = dict(runtime="direct_q", definition=definition, feedback_family="direct_q",
            recipes=deepcopy(scientific[prefix + "_recipes"]), epochs=list(scientific[prefix + "_epochs"]),
            endpoint_epochs=list(scientific[prefix + "_endpoint_epochs"]), stop_at_endpoint=True)
    return families


def stage_plan(scientific, input_output, program_output):
    """List every raw, neural, tree, release and statistical stage in order.

    Paths are portable relative strings; execution supplies the interpreter and
    package location. No existing receipt, model or input array is opened here.
    """
    inp, out = input_output.rstrip("/"), program_output.rstrip("/")
    roots = dict(neural=out + "/neural", tree=out + "/tree", fusion=out + "/fusion")
    families = list(scientific["residual_definitions_without_basin_ids"]) + list(
        scientific["direct_definitions_without_learned_statistics"])
    seeds = scientific["seeds"]
    if len(families) != 9 or len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Retain nine families and three ordered scientific seeds")
    jobs = []

    def inputs(action):
        jobs.append(dict(kind="inputs", action=action, receipt=f"{inp}/actions/{action}-complete.json",
                         folder=None, recoverable=False))

    def neural(action, *, family=None, recipe=None, seed=None):
        root = roots["neural"]
        if action == "fit":
            folder = f"{root}/fits/{family}/{recipe}_s{seed}"
        elif action == "select":
            folder = f"{root}/selection/{family}"
        elif action in ("refit", "repeat-refit"):
            part = "refits" if action == "refit" else "repeat-refits"
            folder = f"{root}/{part}/{family}/s{seed}"
        elif action in ("predict", "repeat-predict"):
            part = "development" if action == "predict" else "repeat-development"
            folder = f"{root}/{part}/{member_name(family, seed)}"
        elif action == "seal":
            folder = root
        else:
            raise ValueError(action)
        filename = "joint-freeze.json" if action == "seal" else (
            "repeat-verification.json" if action.startswith("repeat-") else "report.json")
        jobs.append(dict(kind="neural", action=action, family=family, recipe=recipe, seed=seed,
            folder=folder, receipt=f"{folder}/{filename}", recoverable=action in ("fit", "refit", "repeat-refit")))

    def tree_job(action, *, phase=None, lead=None, role=None):
        root = roots["tree"]
        if action == "fit":
            folder = f"{root}/{phase}/{role}_d{lead}"
        elif action == "repeat-refit":
            folder = f"{root}/repeat-refits/{role}_d{lead}"
        elif action == "select":
            folder = root + "/selection"
        elif action == "seal":
            folder = root
        elif action in ("predict", "repeat-predict"):
            folder = root + ("/development" if action == "predict" else "/repeat-development")
        else:
            raise ValueError(action)
        filename = "early-ready.json" if action == "seal" else (
            "repeat-verification.json" if action.startswith("repeat-") else "report.json")
        jobs.append(dict(kind="tree", action=action, phase=phase, lead=lead, role=role,
                         folder=folder, receipt=f"{folder}/{filename}", recoverable=False))

    def fusion(action):
        root = roots["fusion"]
        folder = root + ("/selection" if action == "select" else "/evaluation")
        receipt = root + "/early-ready.json" if action == "select" else folder + "/report.json"
        jobs.append(dict(kind="fusion", action=action, folder=folder, receipt=receipt, recoverable=False))

    for action in ("raw", "history", "early-training", "supplement", "assemble", "scales",
                   "selection-grid", "early-bundle"):
        inputs(action)
    jobs.append(dict(kind="configuration", action="configure", receipt=out + "/configuration/report.json",
                     folder=out + "/configuration", recoverable=False))
    for family in families:
        key = "residual_recipes" if family in scientific["residual_definitions_without_basin_ids"] else (
            "tide_recipes" if family == "tide" else "lstm_recipes")
        for recipe in scientific[key]:
            for seed in seeds:
                neural("fit", family=family, recipe=recipe, seed=seed)
    for family in families:
        neural("select", family=family)
    programs, menus = scientific["tree_programs"], scientific["tree_menus"]
    if set(menus) != set(programs):
        raise ValueError("Keep the complete tree programme menu")
    for program in programs:
        if not menus[program] or not set(menus[program]) <= set(tree.program_stages(program)):
            raise ValueError("Invalid tree stage menu")
    roles = [role for role in tree.ROLES if any(role in tree.requirements(p, menus[p][0]) for p in programs)]
    for lead in (1, 7):
        for role in roles:
            tree_job("fit", phase="train", lead=lead, role=role)
    tree_job("select")
    for family in families:
        for seed in seeds:
            neural("refit", family=family, seed=seed)
    for family, seed in scientific["refit_repeats"].items():
        neural("repeat-refit", family=family, seed=seed)
    for lead in (1, 7):
        for role in roles:
            tree_job("fit", phase="refit", lead=lead, role=role)
    for value in scientific["tree_refit_repeats"]:
        role, lead = value.rsplit("_d", 1)
        tree_job("repeat-refit", phase="refit", lead=int(lead), role=role)
    tree_job("seal")
    fusion("select")
    neural("seal")
    inputs("development-grid")
    inputs("later-bundle")
    for family in families:
        for seed in seeds:
            neural("predict", family=family, seed=seed)
    for family, seed in scientific["refit_repeats"].items():
        neural("repeat-predict", family=family, seed=seed)
    tree_job("predict")
    if scientific["tree_repeat_prediction"]:
        tree_job("repeat-predict")
    fusion("evaluate")
    jobs.append(dict(kind="analysis", action="statistics", folder=out + "/analysis",
                     receipt=out + "/analysis/report.json", recoverable=False))
    if len({j["receipt"] for j in jobs}) != len(jobs):
        raise ValueError("Every stage must have a separate completion receipt")
    return jobs
