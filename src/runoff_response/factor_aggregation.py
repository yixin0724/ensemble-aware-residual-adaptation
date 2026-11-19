"""Descriptive factor pooling for an aligned collection of frozen forecasts.

Different initializations on common training data are not independent
estimators. Removing their empirical factor covariance is not an unbiasedness
guarantee, nor the expectation of the original ensemble mixture.
"""
import numpy as np


def aggregate_factors(pre, published, probabilities, magnitudes, unit):
    """Return four fixed decoders and their member-covariance accounting.

Member is axis zero. ``pre`` and ``published`` have shape (M,N,L),
probabilities (M,N,L,3) in (center,positive,negative) order, magnitudes
(M,N,L,2), and the common physical unit (N,L). No target is accepted.
The original unprojected mean retains its actual decoder rounding.
"""
    pre, published, p, mu, unit = [np.asarray(v, dtype=np.float64)
                                 for v in (pre, published, probabilities, magnitudes, unit)]
    if pre.ndim != 3 or len(pre) < 2 or published.shape != pre.shape:
        raise ValueError("Use at least two aligned member forecasts")
    if p.shape != (*pre.shape, 3) or mu.shape != (*pre.shape, 2) or unit.shape != pre.shape[1:]:
        raise ValueError("Member factors and common physical units must align")
    if not all(np.isfinite(v).all() for v in (pre, published, p, mu, unit)):
        raise ValueError("All forecast factors must be finite")
    if (p < 0).any() or (mu < 0).any() or (unit <= 0).any():
        raise ValueError("Probabilities and magnitudes are nonnegative; units positive")
    if not np.allclose(p.sum(axis=-1), 1., rtol=0, atol=2e-7):
        raise ValueError("Probabilities must sum to one within float32 decoder precision")
    if not np.array_equal(np.maximum(pre, 0.), published):
        raise ValueError("Published values must retain the original per-member projection")
    probability_mean, magnitude_mean = p[..., 1:].mean(axis=0), mu.mean(axis=0)
    covariance = ((p[..., 1:] - probability_mean) * (mu - magnitude_mean)).mean(axis=0)
    signed = covariance[..., 0] - covariance[..., 1]
    unprojected_mean = pre.mean(axis=0)
    physical_covariance = unit * signed
    member_count = len(pre)
    return dict(
        member_mean=published.mean(axis=0),
        projection_mean=np.maximum(unprojected_mean, 0.),
        factor_means=np.maximum(unprojected_mean - physical_covariance, 0.),
        cross_factors=np.maximum(unprojected_mean - member_count/(member_count-1)*physical_covariance, 0.),
        unprojected_mean=unprojected_mean,
        probability_mean=probability_mean,
        magnitude_mean=magnitude_mean,
        covariance=covariance,
        physical_covariance=physical_covariance,
    )
