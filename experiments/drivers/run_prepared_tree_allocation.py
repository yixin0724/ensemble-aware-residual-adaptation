"""Run the unchanged tree study with an explicitly source-bound CPU allocation."""
import argparse
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.execution import ExecutionBudget, set_threads
from runoff_response.io import read_json, source_record, verify_records
from runoff_response.prepared_tree_study import TreeStudy


class AllocatedTreeStudy(TreeStudy):
    def __init__(self, source_root, configuration, allocation, *, progress=print):
        super().__init__(source_root, configuration, progress=progress)
        path = (self.root / allocation).resolve()
        self.allocation_source = source_record(path, self.root)
        entry_source = source_record(Path(__file__), self.root)
        if self.allocation_source not in self.sources or entry_source not in self.sources:
            raise ValueError("Bind the allocation and entry point in the original configuration")
        policy = read_json(path)
        verify_records(policy["sources"], self.root)
        if policy["format"] != "nine_network_numeric_allocation_v1":
            raise ValueError("Unknown declared numeric allocation")
        if self.mixed.budget.as_dict() != policy["neural_budget"]:
            raise ValueError("The common neural budget differs from the declared allocation")
        self.mixed.budget = ExecutionBudget.from_mapping(policy["tree_budget"])

    def _finish(self, folder, *, later=False, **fields):
        return super()._finish(folder, later=later,
            numerical_allocation=self.allocation_source,
            actual_execution_budget=self.mixed.budget.as_dict(), **fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--action", required=True,
        choices=("fit", "repeat-refit", "select", "seal", "predict", "repeat-predict"))
    parser.add_argument("--phase", choices=("train", "refit"))
    parser.add_argument("--lead", type=int)
    parser.add_argument("--role")
    parser.add_argument("--later-bundle")
    args = parser.parse_args()
    study = AllocatedTreeStudy(args.source_root, args.configuration, args.allocation)
    set_threads(study.mixed.budget)
    with threadpool_limits(limits=study.mixed.budget.threads):
        if args.action in ("fit", "repeat-refit"):
            study.fit(args.phase, args.lead, args.role, repeat=args.action == "repeat-refit")
        elif args.action in ("predict", "repeat-predict"):
            study.predict(args.later_bundle, repeat=args.action == "repeat-predict")
        else:
            getattr(study, args.action)()


if __name__ == "__main__":
    main()
