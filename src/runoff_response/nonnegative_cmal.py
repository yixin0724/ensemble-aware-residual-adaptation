"""Moments after setting negative asymmetric-Laplace samples to zero.

This is an inference diagnostic; it does not change the existing CMAL decoder.
The result E[max(X, 0)] differs from both max(E[X], 0) and E[X | X >= 0].
"""
import numpy as np


def asymmetric_laplace_nonnegative(location, scale, tau):
    """Return E[max(X, 0)] and P(X < 0) for broadcast AL parameters."""
    a, b, p = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64)
                                     for x in (location, scale, tau)])
    if not all(np.isfinite(x).all() for x in (a, b, p)):
        raise ValueError('Finite asymmetric-Laplace parameters are required')
    if np.any(b <= 0) or np.any(p <= 0) or np.any(p >= 1):
        raise ValueError('Scale must be positive and tau strictly between 0 and 1')
    positive_mean = np.empty(a.shape, dtype=np.float64)
    negative_probability = np.empty_like(positive_mean)
    left = a < 0
    al, bl, pl = a[left], b[left], p[left]
    exponent = pl * al / bl
    tail = np.exp(exponent)
    positive_mean[left] = (1 - pl) * (bl / pl) * tail
    # This form is accurate when the negative probability is small.
    negative_probability[left] = pl - (1 - pl) * np.expm1(exponent)

    ar, br, pr = a[~left], b[~left], p[~left]
    z = (1 - pr) * ar / br
    # phi(z) = 1 - (1-exp(-z))/z. Avoid cancellation near zero.
    phi = np.empty_like(z)
    small = z < 1e-4
    t = z[small]
    phi[small] = t * (.5 + t * (-1 / 6 + t * (1 / 24 + t * (-1 / 120 + t / 720))))
    phi[~small] = 1 + np.expm1(-z[~small]) / z[~small]
    # Split the positive left part and complete right part into nonnegative terms.
    positive_mean[~left] = (1 - pr) * (ar + br / pr) + pr * ar * phi
    negative_probability[~left] = pr * np.exp(-z)
    if not np.isfinite(positive_mean).all():
        raise FloatingPointError('Nonfinite positive-part expectation')
    if np.any(positive_mean < 0) or np.any(negative_probability < 0) or np.any(negative_probability > 1):
        raise FloatingPointError('Invalid positive-part moment or probability')
    return positive_mean, negative_probability


def decode_cmal_nonnegative(output, base, scale, components, epsilon=1e-5):
    """Decode component-mean CMAL logits at original runoff units.

    ``output`` is a torch tensor shaped (..., 4*K). Base and scale have the
    same leading shape. Targets and observation labels are never used.
    """
    from .mean_distribution import distribution_parameters

    params = distribution_parameters(output, 'cmal', components, epsilon)
    params = {key: value.detach().cpu().numpy() for key, value in params.items()}
    base, scale = [np.asarray(x, dtype=np.float64) for x in (base, scale)]
    expected = tuple(output.shape[:-1])
    if base.shape != expected or scale.shape != expected:
        raise ValueError('Base and scale must match every sample and lead')
    if not np.isfinite(base).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('A finite base and positive finite target scale are required')
    means = params['component_mean']
    probability = params['probability']
    absolute_location = base[..., None] + scale[..., None] * params['location']
    absolute_scale = scale[..., None] * params['scale']
    component_positive, component_negative = asymmetric_laplace_nonnegative(
        absolute_location, absolute_scale, params['tau'])
    projected_mean = np.maximum(base + scale * (probability * means).sum(axis=-1), 0.)
    rectified_mean = (probability * component_positive).sum(axis=-1)
    tolerance = 2e-10 * np.maximum(1., np.maximum(rectified_mean, projected_mean))
    if np.any(rectified_mean < projected_mean - tolerance):
        raise FloatingPointError('Positive-part mean violates Jensen lower bound')
    return dict(projected_mean=projected_mean, rectified_mean=rectified_mean,
                negative_probability=(probability * component_negative).sum(axis=-1))
