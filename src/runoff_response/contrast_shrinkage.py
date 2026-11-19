"""Experimental point-contrast shrinkage; spread is not a calibrated variance."""
import numpy as np


def contrast_gate(paired_differences):
    """Return mean contrast, empirical spread, and a bounded penalty rule.

    Axis zero indexes paired random seeds. No targets are accepted. The rule
    minimizes (1-g)^2*d^2 + g^2*u, not unknown future forecasting loss.
    """
    x = np.asarray(paired_differences, dtype=np.float64)
    if x.ndim < 2 or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("Require finite paired differences from at least two seeds")
    d = x.mean(axis=0)
    u = ((x-d)**2).mean(axis=0)
    den = d*d+u
    g = np.divide(d*d, den, out=np.ones_like(d), where=den>0)
    return d,u,g


def fit_contrast_coefficient(anchor, direction, target, weights):
    """Fit one scalar in [0,1] for an explicitly permitted calibration support."""
    a,d,y,w = (np.asarray(x,dtype=np.float64) for x in (anchor,direction,target,weights))
    if not (a.shape==d.shape==y.shape==w.shape) or any(not np.isfinite(x).all() for x in (a,d,y,w)):
        raise ValueError("Calibration arrays must have matching finite shapes")
    if (w<0).any() or w.sum()<=0:
        raise ValueError("Positive total calibration mass is required")
    numerator=float(np.sum(w*d*(y-a)))
    denominator=float(np.sum(w*d*d))
    alpha=float(np.clip(numerator/denominator,0,1)) if denominator>0 else 1.0
    return dict(alpha=alpha,numerator=numerator,denominator=denominator,rows=int(y.size))


def apply_contrast(anchor, endpoint, gate, coefficient):
    """Apply a convex point combination without reading any outcome."""
    a,p,g=(np.asarray(x,dtype=np.float64) for x in (anchor,endpoint,gate))
    if a.shape!=p.shape or a.shape!=g.shape or not all(np.isfinite(x).all() for x in (a,p,g)):
        raise ValueError("Prediction arrays must be finite and aligned")
    if not 0<=coefficient<=1 or (g<0).any() or (g>1).any() or (a<0).any() or (p<0).any():
        raise ValueError("Require nonnegative endpoints and convex weights")
    weight=coefficient*g
    q=(1-weight)*a+weight*p
    return np.where(weight==0,a,np.where(weight==1,p,q))
