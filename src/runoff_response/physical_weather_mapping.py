"""Same-information linear physical-weather maps with declared prior centers.

This is ordinary regularized regression, not a novel runoff learner. All
intercepts and slopes are penalized. A forecast residual therefore approaches
the exact matched forecast as the penalty increases. Fits never use query P/Q.
"""
import numpy as np

from . import conditional_weather_paths as conditions
from .paired_reference import endpoint_path

LAMBDAS = (0.001, 0.01, 0.1, 1.0, 10.0)
MONTH_PRIOR = 30.0
PATHS = (("path1", 3), ("path7", 9))


def label(value):
    return format(value, "g").replace(".", "p")


def names():
    return ["seasonal"] + [family + "_l" + label(a)
        for family in ("direct", "residual") for a in LAMBDAS]


def physical_forecast(ds, scalers):
    result = []
    for key, width in PATHS:
        z = np.asarray(ds[key], np.float64)
        mean = np.asarray(scalers[key]["mean"], np.float64)
        std = np.asarray(scalers[key]["std"], np.float64)
        columns = np.arange(6, 6 + 2 * width, 2)
        if z.ndim != 2 or z.shape[1] != 6 + 2 * (width + 1):
            raise ValueError("The original full forecast schema is required")
        if mean.shape != (z.shape[1],) or std.shape != mean.shape or (std <= 0).any():
            raise ValueError("Reuse valid original forecast scalers")
        rain = np.maximum(0.0, z[:, columns] * std[columns] + mean[columns])
        if not np.isfinite(rain).all():
            raise ValueError("Nonfinite exposed forecast")
        result.append(rain)
    return result


def predictor_blocks(ds, scales, lead, forecast):
    blocks = conditions.blocks(ds, scales, lead, "forecast_history")
    weather = np.asarray(blocks["weather"], np.float64).copy()
    columns = np.arange(6, 6 + 2 * forecast.shape[1], 2)
    weather[:, columns] = forecast
    blocks["weather"] = weather
    return blocks


def months(issues, width):
    dates = np.asarray(issues, dtype="datetime64[D]")[:, None] + np.arange(-1, width - 1).astype("timedelta64[D]")
    if np.isnat(dates).any():
        raise ValueError("Finite issue dates required")
    return dates.astype("datetime64[M]").astype(np.int64) % 12


def fit_design(blocks):
    # The nearest-neighbour operator additionally divides by sqrt(block width).
    # Ridge instead uses ordinary unit-variance columns, identically in both arms.
    _, stats = conditions.fit_blocks(blocks)
    return transform_design(blocks, stats), stats


def transform_design(blocks, statistics):
    if tuple(blocks) != tuple(statistics):
        raise ValueError("Preserve the frozen predictor ordering")
    result = []
    for name, values in blocks.items():
        s = statistics[name]
        active = np.asarray(s["active"], bool)
        mean, std = np.asarray(s["mean"]), np.asarray(s["std"])
        result.append((np.asarray(values, np.float64)[:, active] - mean[active]) / std[active])
    z = np.concatenate(result, axis=1)
    if not z.shape[1] or not np.isfinite(z).all():
        raise ValueError("Finite nonconstant standardized predictors required")
    return z


def fit(training, scales, library, scalers, cutoff, *, guard=None):
    boundary = np.datetime64(cutoff, "D")
    for key in ("issue", "target_date", "site_index"):
        np.testing.assert_array_equal(training[key], library[key])
    valid, maturity = library["valid"], library["maturity"]
    if valid.dtype != bool or valid.shape != (len(training["issue"]), 2):
        raise ValueError("Two explicit mature reference supports required")
    if not valid.all() or (maturity[valid] > boundary).any():
        raise ValueError("Do not fit missing or immature reference weather")
    np.testing.assert_array_equal(maturity, training["target_date"] + np.timedelta64(2, "D"))
    forecasts = physical_forecast(training, scalers)
    fitted = dict(kind="physical_weather_mapping_v1", lambdas=list(LAMBDAS),
        month_prior=MONTH_PRIOR, cutoff=str(boundary), training_rows=len(training["issue"]),
        intercept_penalized=True, centers=["training_position_mean", "matched_F"], stations=[])
    maximum_equation_error = 0.0
    for j, (key, width) in enumerate(PATHS):
        blocks = predictor_blocks(training, scales, j, forecasts[j])
        for station in np.unique(training["site_index"]):
            rows = np.flatnonzero((training["site_index"] == station) & valid[:, j])
            y = np.asarray(library["physical_" + key][rows], np.float64)
            if y.shape != (len(rows), width) or not np.isfinite(y).all() or (y < 0).any():
                raise ValueError("Mature nonnegative physical P required")
            z, stats = fit_design({k: v[rows] for k, v in blocks.items()})
            x = np.column_stack((np.ones(len(rows)), z))
            annual = y.mean(axis=0)
            mm = months(training["issue"][rows], width)
            count = np.empty((12, width), np.int64)
            seasonal = np.empty((12, width), np.float64)
            for month in range(12):
                take = mm == month
                count[month] = take.sum(axis=0)
                seasonal[month] = (np.where(take, y, 0.0).sum(axis=0) + MONTH_PRIOR * annual) / (count[month] + MONTH_PRIOR)
            gram = (x.T @ x) / len(rows)
            coefficients = {}
            for family, base in (("direct", annual[None, :]), ("residual", forecasts[j][rows])):
                rhs = (x.T @ (y - base)) / len(rows)
                for alpha in LAMBDAS:
                    matrix = gram + alpha * np.eye(gram.shape[0])
                    beta = np.linalg.solve(matrix, rhs)
                    error = float(np.max(np.abs(matrix @ beta - rhs)) / max(1.0, float(np.max(np.abs(rhs)))))
                    maximum_equation_error = max(maximum_equation_error, error)
                    if error > 1e-10 or not np.isfinite(beta).all():
                        raise ArithmeticError("Regularized equation failed")
                    coefficients[family + "_l" + label(alpha)] = beta.tolist()
            # Exact F is an affine member of this transformed feature space.
            offset = 1 + sum(v["effective_dimensions"] for k, v in stats.items()
                             if list(stats).index(k) < list(stats).index("weather"))
            weather_stats = stats["weather"]
            active = np.flatnonzero(weather_stats["active"])
            identity = np.zeros((x.shape[1], width), np.float64)
            for d, column in enumerate(range(6, 6 + 2 * width, 2)):
                match = np.flatnonzero(active == column)
                if len(match) != 1:
                    raise ValueError("A physical forecast coordinate is constant in the fitting pool")
                identity[0, d] = weather_stats["mean"][column]
                identity[offset + int(match[0]), d] = weather_stats["std"][column]
            reconstructed = x @ identity
            identity_error = float(np.max(np.abs(reconstructed - forecasts[j][rows])))
            if identity_error > 1e-10:
                raise ArithmeticError("Forecast affine identity does not match the design")
            fitted["stations"].append(dict(site_index=int(station), lead_index=j, rows=len(rows),
                latest_maturity=str(maturity[rows, j].max()), statistics=stats,
                annual_mean=annual.tolist(), seasonal=seasonal.tolist(), monthly_counts=count.tolist(),
                coefficients=coefficients, identity_coefficients=identity.tolist(),
                maximum_identity_error=identity_error))
            if guard is not None:
                guard.check()
    fitted["maximum_normal_equation_error"] = maximum_equation_error
    return fitted


def predict(fitted, query, scales, scalers, *, guard=None):
    if (fitted["kind"] != "physical_weather_mapping_v1" or tuple(fitted["lambdas"]) != LAMBDAS
            or fitted["month_prior"] != MONTH_PRIOR or not fitted["intercept_penalized"]):
        raise ValueError("The frozen finite map definition changed")
    if (np.asarray(query["issue"], dtype="datetime64[D]") < np.datetime64(fitted["cutoff"])).any():
        raise ValueError("A map may only be applied after its fitting boundary")
    forecasts = physical_forecast(query, scalers)
    output = {name: [np.full(x.shape, np.nan, np.float64) for x in forecasts] for name in names()}
    clipping = {name: [0, 0] for name in names()}
    maximum_identity_error = 0.0
    for j, (_, width) in enumerate(PATHS):
        blocks = predictor_blocks(query, scales, j, forecasts[j])
        for station in np.unique(query["site_index"]):
            rows = np.flatnonzero(query["site_index"] == station)
            matches = [s for s in fitted["stations"] if s["site_index"] == station and s["lead_index"] == j]
            if len(matches) != 1:
                raise ValueError("Every query basin and lead needs a unique fitted map")
            model = matches[0]
            z = transform_design({k: v[rows] for k, v in blocks.items()}, model["statistics"])
            x = np.column_stack((np.ones(len(rows)), z))
            error = float(np.max(np.abs(x @ np.asarray(model["identity_coefficients"]) - forecasts[j][rows])))
            maximum_identity_error = max(maximum_identity_error, error)
            if error > 1e-9:
                raise ArithmeticError("Query F is not represented by the fixed identity coefficients")
            mm = months(query["issue"][rows], width)
            output["seasonal"][j][rows] = np.asarray(model["seasonal"])[mm, np.arange(width)[None, :]]
            for name, beta in model["coefficients"].items():
                base = forecasts[j][rows] if name.startswith("residual_") else np.asarray(model["annual_mean"])[None, :]
                raw = base + x @ np.asarray(beta, np.float64)
                clipping[name][j] += int((raw < 0).sum())
                output[name][j][rows] = np.maximum(raw, 0.0)
            if guard is not None:
                guard.check()
    for values in output.values():
        if any(not np.isfinite(v).all() or (v < 0).any() for v in values):
            raise FloatingPointError("An issued mapping was missing or invalid")
    return output, dict(negative_positions_before_projection=clipping,
        maximum_identity_error=maximum_identity_error, rows=len(query["issue"]),
        query_reference_P_or_Q_used=False)


def encode(paths, scalers):
    return [endpoint_path(p, scalers[key]) for p, (key, _) in zip(paths, PATHS)]
