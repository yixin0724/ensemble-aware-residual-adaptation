"""Training-only residual-risk weights and shrinkage after nonnegative projection."""
import numpy as np

from . import boosted_system_readout as tree

MODES = ("equal", "risk")
GAMMAS = (0., .01, .05, .1, .25, .5, 1.)
SMOOTHING = .1


def view(features, ds, anchor, j, mask, mode):
    if mode not in MODES:
        raise ValueError(mode)
    result = tree.view(features, ds, anchor, j, mask)
    site = ds["site_index"][result["rows"]]
    counts = result["basin_counts"]
    risk = np.bincount(site, weights=result["target"]**2, minlength=len(counts))/counts
    floor = SMOOTHING*float(np.median(risk))
    if not (np.isfinite(risk).all() and np.all(risk >= 0) and floor > 0):
        raise ValueError("The declared training-risk weighting has an invalid scale")
    equal = result["weight"].copy()
    if mode == "risk":
        weight = equal/(risk[site]+floor)
        weight /= weight.mean()
        result["weight"] = weight
    result["equal_weight"] = equal
    result["risk_by_basin"] = risk
    result["risk_floor"] = floor
    result["weight_by_basin"] = np.bincount(site, weights=result["weight"], minlength=len(counts))
    result["constant"] = float(np.average(result["target"], weights=result["weight"]))
    np.testing.assert_allclose(result["weight"].mean(), 1., rtol=0, atol=1e-12)
    if not (np.isfinite(result["weight"]).all() and np.all(result["weight"] > 0)):
        raise ValueError("Residual-risk weights must be finite and positive")
    return result


def weight_record(v):
    w = v["weight"]
    return dict(training_rows=len(v["rows"]), basin_counts=v["basin_counts"].tolist(),
        normalized_anchor_risk=v["risk_by_basin"].tolist(), smoothing=SMOOTHING,
        floor=v["risk_floor"], basin_total_weight=v["weight_by_basin"].tolist(),
        mean=float(w.mean()), minimum=float(w.min()), maximum=float(w.max()),
        effective_rows=float(w.sum()**2/(w@w)), constant=v["constant"])


def blend(anchor, full, support, gamma):
    if gamma not in GAMMAS:
        raise ValueError("Use the declared finite shrinkage menu")
    out = np.full(len(anchor), np.nan)
    if gamma == 0:
        out[support] = anchor[support]
    elif gamma == 1:
        out[support] = full[support]
    else:
        out[support] = (1.-gamma)*anchor[support]+gamma*full[support]
    if not (np.isfinite(out[support]).all() and np.all(out[support] >= 0)):
        raise FloatingPointError("A convex combination of issued nonnegative points failed")
    return out


def score(ds, q, mask, j):
    """Same equal-basin mean log RMSE as the original scorer, without repeated scans."""
    site = ds["site_index"][mask]
    error = q[mask]-ds["y"][mask, j]
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("Score all declared finite target rows")
    count = np.bincount(site)
    mse = np.bincount(site, weights=error**2)[count > 0]/count[count > 0]
    if np.any(mse <= 0):
        raise ValueError("The logarithmic score requires strictly positive basin risk")
    return float(np.mean(.5*np.log(mse)))
