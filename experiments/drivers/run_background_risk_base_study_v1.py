"""Run the retained base models under the new cohort's explicit metric policy."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from threadpoolctl import threadpool_limits
from runoff_response.execution import set_threads
from runoff_response.io import read_json, source_record
from runoff_response.prepared_fusion_study import FusionStudy
from runoff_response.recoverable_mixed_study import RecoverableMixedStudy
from runoff_response.retained_fusion_inputs import local_path
import background_risk_confirmation_metric_v1 as metric


@contextmanager
def bound_study(source_root, configuration, policy_path, *, kind,
                output=None, allocation=None, resume=False, progress=print):
    root = Path(source_root).resolve()
    config_path, policy_path = local_path(root, configuration), local_path(root, policy_path)
    plan, policy = read_json(config_path), read_json(policy_path)
    required = [source_record(p, root) for p in (Path(__file__), Path(metric.__file__), policy_path,
        CODE / "src/runoff_response/zero_safe_basin_score.py")]
    if any(record not in plan["sources"] for record in required):
        raise ValueError("Bind the new cohort metric entry, policy and numerical implementation")
    with metric.score_scope(policy, root) as identity:
        if kind == "neural":
            if output is None or allocation is not None:
                raise ValueError("Neural execution needs its own output and configuration budget")
            study = RecoverableMixedStudy(root, configuration, output, resume=resume, progress=progress)
        elif kind == "tree":
            if allocation is None or output is not None or resume:
                raise ValueError("Tree execution needs its explicit allocation")
            from run_prepared_tree_allocation import AllocatedTreeStudy
            study = AllocatedTreeStudy(root, configuration, allocation, progress=progress)
        elif kind == "fusion":
            if output is not None or allocation is not None or resume:
                raise ValueError("Base fusion uses its declared configuration")
            study = FusionStudy(root, configuration, progress=progress)
        else:
            raise ValueError("Unknown base study kind")
        participants = [study]
        if kind == "tree":
            participants.append(study.mixed)
        elif kind == "fusion":
            participants += [study.tree, study.mixed]
        for participant in participants:
            if any(record not in participant.plan["sources"] for record in required):
                raise ValueError("A nested study does not bind the new metric policy")
        mixed = study if kind == "neural" else study.mixed
        if mixed.early_spec["sites"] != identity["sites"]:
            raise ValueError("The base study and metric retain different effective cohorts")
        yield study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "configuration", "score-policy", "kind", "action"):
        parser.add_argument("--" + name, required=True)
    for name in ("output", "allocation", "family", "recipe", "phase", "role", "later-bundle"):
        parser.add_argument("--" + name)
    for name in ("seed", "lead"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with bound_study(args.source_root, args.configuration, args.score_policy, kind=args.kind,
            output=args.output, allocation=args.allocation, resume=args.resume) as study:
        budget = study.budget if args.kind == "neural" else study.mixed.budget
        if args.kind != "neural":
            set_threads(budget)
        with threadpool_limits(limits=budget.threads):
            if args.kind == "neural":
                study.run(args.action, family=args.family, recipe=args.recipe,
                          seed=args.seed, later_bundle=args.later_bundle)
            elif args.kind == "tree":
                if args.action in ("fit", "repeat-refit"):
                    study.fit(args.phase, args.lead, args.role, repeat=args.action == "repeat-refit")
                elif args.action in ("predict", "repeat-predict"):
                    study.predict(args.later_bundle, repeat=args.action == "repeat-predict")
                elif args.action in ("select", "seal"):
                    getattr(study, args.action)()
                else:
                    raise ValueError("Unknown tree action")
            elif args.action == "evaluate":
                study.evaluate(args.later_bundle)
            elif args.action == "select":
                study.select()
            else:
                raise ValueError("Unknown fusion action")


if __name__ == "__main__":
    main()
