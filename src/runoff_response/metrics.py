"""Basin-equal selection and paired evaluation; no averaging of daily percentage errors."""
import numpy as np


def selection_scores(y, prediction, sites):
    values = [.5 * np.log(np.maximum(np.mean((y[sites == si] - prediction[sites == si])**2, axis=0), 1e-20))
              for si in np.unique(sites)]
    return np.mean(values, axis=0)


def half_year_score(ds, prediction):
    months = ds['issue'].astype('datetime64[M]').astype(int) % 12 + 1
    values = []
    for group in (months <= 6, months > 6):
        if not group.any() or not np.array_equal(np.unique(ds['site_index'][group]), np.unique(ds['site_index'])):
            raise ValueError('Every selection basin must occur in both half years')
        values.append(selection_scores(ds['y'][group], prediction[group], ds['site_index'][group]))
    return float(np.mean(values))


def metrics(y, prediction):
    error = prediction - y
    mse = float(np.mean(error * error))
    variance = float(np.var(y))
    return dict(n=len(y), rmse=float(np.sqrt(mse)), mae=float(np.mean(np.abs(error))), bias=float(np.mean(error)),
                nse=1 - mse / variance if variance > 0 else None)


def convex_weight(y, a, b):
    difference = b - a
    denominator = float(difference @ difference)
    return float(np.clip(difference @ (y - a) / denominator, 0., 1.)) if denominator else 0.
