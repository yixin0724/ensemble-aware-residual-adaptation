"""Bounded scalar residual laws with known means for mechanism experiments.

These artificial laws are neither hydrological observations nor new runoff
confirmation data. They expose both a natural component mean and a matched
mean whose varying components cancel. The continuous controls have no latent
event partition in their generator.
"""
from itertools import product

import numpy as np

BASE = 5.0
CENTER_HALF_WIDTH = 0.1
AMPLITUDE_RELATIVE_HALF_WIDTH = 0.5


def specifications():
    values = []
    for family, rate, predictability in product(("mixture_free_mean", "mixture_fixed_mean"), (.02, .08), (0., .8)):
        values.append(dict(name=f"{family}_r{rate:g}_e{predictability:g}", family=family,
                           positive_rate=rate, predictability=predictability))
    for width in (.5, 2.):
        values.append(dict(name=f"continuous_uniform_w{width:g}", family="continuous_uniform", half_width=width))
    return values


def _inputs(x, specification):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all() or (np.abs(x) > 1.).any():
        raise ValueError("Expected eight finite observed features in [-1, 1]")
    if specification not in specifications():
        raise ValueError("Use an explicitly declared controlled law")
    return x


def law(x, specification):
    """Return mixture masses and interval endpoints for Z conditional on X.

    Each component is uniform on its own interval. Mixture cases have three
    disjoint event ranges; the continuous control has a single interval.
    """
    x = _inputs(x, specification)
    mean_signal = .1*np.sin(np.pi*x[:, 0])+.1*x[:, 1]
    if specification["family"] == "continuous_uniform":
        width = specification["half_width"]
        return dict(mass=np.ones((len(x), 1)), lower=(mean_signal-width)[:, None],
                    upper=(mean_signal+width)[:, None], mean_signal=mean_signal)
    rate, eta = specification["positive_rate"], specification["predictability"]
    positive = rate*(1+eta*x[:, 2])
    negative = .5*rate*(1-eta*x[:, 2])
    none = 1-positive-negative
    mu_positive, mu_negative = 2+.5*x[:, 3], 1.25+.25*x[:, 4]
    center = mean_signal.copy()
    if specification["family"] == "mixture_fixed_mean":
        center = (mean_signal-positive*(1+mu_positive)+negative*(1+mu_negative))/none
    low = np.column_stack((center-CENTER_HALF_WIDTH, 1+.5*mu_positive, -1-1.5*mu_negative))
    high = np.column_stack((center+CENTER_HALF_WIDTH, 1+1.5*mu_positive, -1-.5*mu_negative))
    if ((np.abs(low[:, 0]) >= 1).any() or (np.abs(high[:, 0]) >= 1).any()
            or (low[:, 1] <= 1).any() or (high[:, 2] >= -1).any()):
        raise ValueError("The declared mixture does not respect its event support")
    return dict(mass=np.column_stack((none, positive, negative)), lower=low, upper=high,
                mean_signal=mean_signal)


def oracle(x, specification):
    """Exact law moments and ideal C targets, evaluated at the supplied X."""
    values = law(x, specification)
    mass, low, high = (values[k] for k in ("mass", "lower", "upper"))
    widths = high-low
    means = .5*(low+high)
    mean = np.sum(mass*means, axis=1)
    second = np.sum(mass*(means**2+widths**2/12.), axis=1)
    variance = second-mean**2
    # Integrate each tail on its intersection with the interval, including
    # zero-probability tails. No division by an empty event is performed.
    positive_lower = np.maximum(low, 1.)
    positive_width = np.maximum(high-positive_lower, 0.)
    negative_upper = np.minimum(high, -1.)
    negative_width = np.maximum(negative_upper-low, 0.)
    p_positive = np.sum(mass*positive_width/widths, axis=1)
    p_negative = np.sum(mass*negative_width/widths, axis=1)
    excess_positive = np.sum(mass*positive_width/widths*(.5*(positive_lower+high)-1.), axis=1)
    excess_negative = np.sum(mass*negative_width/widths*(-1.-.5*(low+negative_upper)), axis=1)
    mu_positive = np.divide(excess_positive, p_positive, out=np.zeros_like(mean), where=p_positive>0)
    mu_negative = np.divide(excess_negative, p_negative, out=np.zeros_like(mean), where=p_negative>0)

    def primitive(z):
        return np.where(z < -1., -z-.5, np.where(z > 1., z-.5, .5*z**2))

    center = np.sum(mass*(primitive(high)-primitive(low))/widths, axis=1)
    probability = np.column_stack((1-p_positive-p_negative, p_positive, p_negative))
    magnitude = np.column_stack((mu_positive, mu_negative))
    if (variance < 0).any() or (BASE+low <= 0).any():
        raise ValueError("Invalid variance or a target crossing the zero-flow projection")
    return dict(mean=mean, runoff_mean=BASE+mean, variance=variance, center=center,
                probability=probability, magnitude=magnitude,
                magnitude_defined=np.column_stack((p_positive>0, p_negative>0)))


def draw(x, specification, rng):
    """Draw noisy Z labels from the declared conditional uniform mixtures."""
    values = law(x, specification)
    n = len(values["mass"])
    uniforms = rng.random((n, 2))
    cumulative = np.cumsum(values["mass"], axis=1)
    np.testing.assert_allclose(cumulative[:, -1], 1., rtol=0, atol=2e-15)
    cumulative[:, -1] = 1.  # Cover the final floating-point boundary exactly.
    category = (uniforms[:, :1] >= cumulative).sum(axis=1)
    if (category >= values["mass"].shape[1]).any():
        raise ValueError("The mixture masses failed to cover a unit interval")
    index = np.arange(n)
    low, high = values["lower"][index, category], values["upper"][index, category]
    z = low+(high-low)*uniforms[:, 1]
    return z
