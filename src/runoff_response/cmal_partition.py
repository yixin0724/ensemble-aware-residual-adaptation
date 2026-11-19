"""Stable bounded-center and signed-excess moments of a fixed CMAL density.

This is an analytic representation of an existing density, not a new density
or a replacement for its original, cancellation-safe point decoder.
"""
import numpy as np
from .nonnegative_cmal import asymmetric_laplace_nonnegative


def _exponential_average(z):
    z = np.asarray(z, float)
    return np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z != 0)


def asymmetric_laplace_partition(location, scale, tau):
    """Partition at -1 and +1, integrating the center on its bounded interval."""
    a, b, p = np.broadcast_arrays(*[np.asarray(x, float) for x in (location, scale, tau)])
    upper, _ = asymmetric_laplace_nonnegative(a-1., b, p)
    lower, _ = asymmetric_laplace_nonnegative(-1.-a, b, 1.-p)
    lower_probability = np.empty(a.shape)
    left = -1. < a
    lower_probability[left] = p[left]*np.exp((1.-p[left])*(-1.-a[left])/b[left])
    z = -p[~left]*(-1.-a[~left])/b[~left]
    lower_probability[~left] = p[~left]-(1.-p[~left])*np.expm1(z)
    upper_probability = np.empty(a.shape)
    right = 1. >= a
    upper_probability[right] = (1.-p[right])*np.exp(-p[right]*(1.-a[right])/b[right])
    z = (1.-p[~right])*(1.-a[~right])/b[~right]
    upper_probability[~right] = (1.-p[~right])-p[~right]*np.expm1(z)

    midpoint = np.clip(a, -1., 1.)
    left_length, right_length = midpoint+1., 1.-midpoint
    survival_integral = np.zeros(a.shape)
    center_probability = np.zeros(a.shape)
    take = left_length > 0
    length = left_length[take]
    rate = (1.-p[take])/b[take]
    edge = p[take]*np.exp(rate*(midpoint[take]-a[take]))
    survival_integral[take] += length*(1.-edge*_exponential_average(rate*length))
    center_probability[take] += edge*(-np.expm1(-rate*length))
    take = right_length > 0
    length = right_length[take]
    rate = p[take]/b[take]
    edge = (1.-p[take])*np.exp(-rate*(midpoint[take]-a[take]))
    survival_integral[take] += length*edge*_exponential_average(rate*length)
    center_probability[take] += edge*(-np.expm1(-rate*length))
    center = -1.+survival_integral
    probabilities = np.stack((center_probability, upper_probability, lower_probability), axis=-1)
    if (not np.isfinite(center).all() or np.any(np.abs(center)>1.+2e-14)
            or np.any(probabilities<0) or not np.allclose(probabilities.sum(axis=-1),1.,rtol=2e-13,atol=2e-13)):
        raise FloatingPointError('Invalid bounded AL partition')
    return dict(center=np.clip(center,-1.,1.), probability=probabilities,
                contribution=np.stack((upper,lower),axis=-1))


def decode_cmal_partition(output, components, epsilon=1e-5):
    """Use float64 distribution parameters and preserve the original point mean."""
    from .mean_distribution import distribution_parameters
    tensors = distribution_parameters(output,'cmal',components,epsilon)
    raw = (tensors['probability']*tensors['component_mean']).sum(dim=-1).detach().cpu().numpy()
    parameters = {k:v.detach().cpu().numpy() for k,v in tensors.items()}
    part = asymmetric_laplace_partition(parameters['location'],parameters['scale'],parameters['tau'])
    w = parameters['probability']
    center = np.sum(w*part['center'],axis=-1)
    probabilities = np.sum(w[...,None]*part['probability'],axis=-2)
    contributions = np.sum(w[...,None]*part['contribution'],axis=-2)
    magnitudes = np.divide(contributions,probabilities[...,1:],out=np.zeros_like(contributions),where=probabilities[...,1:]>0)
    if np.any((probabilities[...,1:]==0)&(contributions>0)) or not np.isfinite(magnitudes).all():
        raise FloatingPointError('Conditional CMAL excess is not numerically representable')
    reconstructed = center+contributions[...,0]-contributions[...,1]
    tolerance = 5e-11*np.maximum(1.,np.maximum(np.max(contributions,axis=-1),np.abs(raw)))
    if np.any(np.abs(reconstructed-raw)>tolerance):
        raise FloatingPointError('CMAL partition fails the mean identity')
    return dict(raw_residual=raw,center=center,probability=probabilities,
                magnitude=magnitudes,contribution=contributions,
                mean_identity_difference=reconstructed-raw)
