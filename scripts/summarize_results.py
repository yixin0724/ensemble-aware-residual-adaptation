"""Read the saved paper scores without downloading data or training models."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def summarize():
    report = json.loads((ROOT / "results/reference/scientific-report.json").read_text())
    summaries = {(r["model"], r["lead"]): r for r in report["full_period_summaries"]}
    references = [
        ("Historical baseline B", "B"),
        ("Selected strong conventional system", "selected_strong_ordinary"),
        ("Matched isolated adaptation", "BR_C_isolated_matched_S"),
    ]
    rows = []
    for label, reference in references:
        row = {"comparison": label}
        for lead in (1, 7):
            main = summaries["BR_C_full_S", lead]
            other = summaries[reference, lead]
            row[f"D+{lead} NMSE reduction (%)"] = 100 * (1 - main["macro_nmse"] / other["macro_nmse"])
            row[f"D+{lead} MSE reduction (%)"] = 100 * (1 - main["macro_mse"] / other["macro_mse"])
        rows.append(row)
    return dict(
        role="Saved-score summary, not a new experiment", main_system="BR_C_full_S",
        basins=60, reported_systems=58, comparisons=rows,
        primary_comparisons=report["primary_comparisons"],
        uncertainty_note="All four multiplicity-adjusted primary intervals include zero.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    result = summarize()
    if args.format == "json":
        print(json.dumps(result, indent=2))
        return
    print("| Reference | D+1 NMSE reduction | D+7 NMSE reduction |")
    print("| --- | ---: | ---: |")
    for row in result["comparisons"]:
        print(f"| {row['comparison']} | {row['D+1 NMSE reduction (%)']:.2f}% | {row['D+7 NMSE reduction (%)']:.2f}% |")
    print("\nPositive values indicate lower error. All four adjusted primary intervals include zero.")
    print("This reads saved results. It does not retrain models or recompute uncertainty.")


if __name__ == "__main__":
    main()
