"""Rebuild one declared basin/lead's historical recipe from a local daily panel."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from runoff_response.execution import ExecutionBudget, ExecutionGuard
from runoff_response.historical_baseline import BaselineRecipe, prepare_history, select_and_refit
from runoff_response.io import sha256, timestamp, write_json


def main(panel_path, site, horizon, output, expected_panel_sha256=None):
    panel_path, output = Path(panel_path).resolve(), Path(output).resolve()
    actual = sha256(panel_path)
    if expected_panel_sha256 is not None and actual != expected_panel_sha256:
        raise ValueError("Panel hash differs from the declared input")
    output.mkdir(parents=True, exist_ok=False)
    budget, recipe = ExecutionBudget(), BaselineRecipe()
    guard = ExecutionGuard(budget, output)
    report = dict(created_utc=timestamp(), status="running", site=site, horizon=horizon,
                  panel_sha256=actual, panel_name=panel_path.name, panel_bytes=panel_path.stat().st_size,
                  recipe=asdict(recipe), execution=budget.as_dict(),
                  code_sha256=sha256(Path(__file__)),
                  module_sha256=sha256(CODE / "src/runoff_response/historical_baseline.py"))
    try:
        with np.load(panel_path, allow_pickle=False) as data:
            panel = {"dates": data["dates"]}
            for key in ("Q", "P", "T"):
                panel[key] = data[site + "__" + key] if site + "__" + key in data else data[key]
        guard.check()
        cases, features = prepare_history(panel, horizon)
        with (output / "history.npz").open("xb") as stream:
            np.savez_compressed(stream, **cases)
        guard.begin_training()
        with threadpool_limits(limits=budget.threads):
            annual, selection, selection_report = select_and_refit(cases, site=site, horizon=horizon,
                features=features, recipe=recipe, check=guard.check)
        guard.end_training()
        with (output / "selection-1999.npz").open("xb") as stream:
            np.savez_compressed(stream, **selection)
        folds = []
        for year, checkpoint in annual.items():
            path = output / f"before-{year}.joblib"
            joblib.dump(checkpoint, path)
            folds.append(dict(prediction_year=year, config=checkpoint["config"], training_n=checkpoint["n"],
                              scale=checkpoint["scale"], last_target=checkpoint["last_target"],
                              model_sha256=sha256(path), model_bytes=path.stat().st_size))
        report.update(selection_report, status="completed", folds=folds, features=features,
                      rows=len(cases["y"]), history_sha256=sha256(output / "history.npz"),
                      selection_arrays_sha256=sha256(output / "selection-1999.npz"), resources=guard.check())
    except Exception as exc:
        report.update(status="stopped", error=repr(exc))
        raise
    finally:
        guard.close()
        write_json(output / "report.json", report)
    print(dict(status="completed", site=site, horizon=horizon, selected=report["selected"],
               annual_folds=len(report["folds"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--horizon", type=int, choices=(3, 9), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-panel-sha256")
    args = parser.parse_args()
    main(args.panel, args.site, args.horizon, args.output, args.expected_panel_sha256)
