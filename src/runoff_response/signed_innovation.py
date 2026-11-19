"""Signed mature-error candidates and the location of nonnegative projection."""
import numpy as np
from .error_memory import feature_names, MEMBERS, LEADS, HALF_LIVES


def signed_candidate_bank(predictions, scale, memory, target, same_only=False):
    names=feature_names();horizons=(target,) if same_only else (target,1-target)
    kernels=[np.zeros((len(memory),4))];labels=['none']
    for j in horizons:
        for statistic in ('latest',*[f'mean_t{t}' for t in HALF_LIVES]):
            columns=[names.index(f'{statistic}_h{LEADS[j]}_{m}') for m in MEMBERS]
            e=memory[:,columns]
            for sign,label in ((1.,'subtract'),(-1.,'add')):
                kernels.append(sign*e);labels.append(f'{label}_{statistic}_h{LEADS[j]}')
    current=predictions[:,target]/scale[:,target,None]
    return current[:,:,None]-np.stack(kernels,axis=2),labels


def projection_comparison(candidates,weights):
    c=np.asarray(candidates,dtype=np.float64);w=np.asarray(weights,dtype=np.float64)
    if c.shape!=w.shape or c.ndim!=3 or np.any(w < -1e-12):
        raise ValueError('Invalid candidate/weight arrays')
    if not np.isfinite(c).all() or not np.isfinite(w).all() or not np.allclose(w.sum(axis=(1,2)),1.,atol=1e-6):
        raise ValueError('Weights must be finite simplex values')
    early=np.sum(w*np.maximum(c,0.),axis=(1,2))
    late=np.maximum(np.sum(w*c,axis=(1,2)),0.)
    gap=early-late
    if np.min(gap)<-1e-10:raise AssertionError('Convex projection inequality failed')
    return early,late,gap
