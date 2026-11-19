"""Run one prepared study stage with an explicitly source-bound NMSE policy.

This entry supports a new source root and new output directories. It does not
reuse the live study's v1 fitting identities, admission, or original clock.
The caller prepares and admits the complete new run before executing stages.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

from threadpoolctl import threadpool_limits
from runoff_response.execution import set_threads
from runoff_response.io import read_json, source_record, verify_records
from runoff_response.prepared_mixed_study import _path
from runoff_response.prepared_fusion_study import FusionStudy
from runoff_response.recoverable_mixed_study import RecoverableMixedStudy
from runoff_response.zero_safe_basin_score import CRITERION, score_scope


ACTIONS = {
    "neural": {"inspect", "fit", "select", "refit", "repeat-refit", "seal",
               "predict", "repeat-predict", "evaluate"},
    "tree": {"inspect", "fit", "select", "repeat-refit", "seal", "predict", "repeat-predict"},
    "fusion": {"inspect", "select", "evaluate"},
}


@contextmanager
def bound_study(source_root, configuration, policy_path, *, kind,
                output=None, allocation=None, resume=False, progress=print):
    """Keep policy validation, class construction and execution in one scope."""
    root = Path(source_root).resolve()
    config_path, policy_path = _path(root, configuration), _path(root, policy_path)
    plan, policy = read_json(config_path), read_json(policy_path)
    verify_records(policy["sources"], root)
    required = [source_record(p, root) for p in
                (Path(__file__), policy_path, CODE / "src/runoff_response/zero_safe_basin_score.py")]
    if any(record not in plan["sources"] for record in required):
        raise ValueError("Bind this entry, its scoring implementation and the policy in the new configuration")
    with score_scope(policy):
        if kind == "neural":
            if output is None or allocation is not None:
                raise ValueError("A neural stage requires its explicit output and uses its configuration budget")
            study = RecoverableMixedStudy(root, configuration, output, resume=resume, progress=progress)
        elif kind == "tree":
            if allocation is None or output is not None or resume:
                raise ValueError("A tree stage requires its explicit allocation and configured output")
            from run_prepared_tree_allocation import AllocatedTreeStudy
            study = AllocatedTreeStudy(root, configuration, allocation, progress=progress)
        elif kind == "fusion":
            if output is not None or allocation is not None or resume:
                raise ValueError("A fusion stage uses its configured output and common neural budget")
            study = FusionStudy(root, configuration, progress=progress)
        else:
            raise ValueError("Unknown study kind")
        # Tree/fusion construction reads the nested neural configuration too.
        # Every participating configuration must declare the same metric entry.
        participants = [study]
        if kind == "tree":
            participants.append(study.mixed)
        elif kind == "fusion":
            participants.extend([study.tree, study.mixed])
        for participant in participants:
            if any(record not in participant.plan["sources"] for record in required):
                raise ValueError("A nested study configuration does not bind this NMSE entry and policy")
        yield study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--score-policy", required=True)
    parser.add_argument("--kind", choices=tuple(ACTIONS), required=True)
    parser.add_argument("--action", required=True)
    parser.add_argument("--output")
    parser.add_argument("--allocation")
    parser.add_argument("--family")
    parser.add_argument("--recipe")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--phase", choices=("train", "refit"))
    parser.add_argument("--lead", type=int, choices=(1, 7))
    parser.add_argument("--role")
    parser.add_argument("--later-bundle")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action not in ACTIONS[args.kind]:
        parser.error("The requested action is not supported by this study kind")
    with bound_study(args.source_root, args.configuration, args.score_policy,
                     kind=args.kind, output=args.output, allocation=args.allocation,
                     resume=args.resume) as study:
        budget = study.budget if args.kind == "neural" else study.mixed.budget
        if args.action == "inspect":
            print(json.dumps(dict(status="configuration_inspected", kind=args.kind,
                criterion=CRITERION, configuration_sha256=study.config_sha,
                source_root=str(study.root), output=str(study.out), budget=budget.as_dict(),
                output_initialized=False, numerical_values_loaded=False,
                complete_reproduction_not_performed=True)), flush=True)
            return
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
                else:
                    getattr(study, args.action)()
            elif args.action == "evaluate":
                study.evaluate(args.later_bundle)
            else:
                study.select()


if __name__ == "__main__":
    main()
