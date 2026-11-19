"""Ordinary teacher shrinkage control for delayed linear point correction.

For t=(1-gamma)r+gamma*f and fixed features, the actual-target cross
moment and correction coefficients are multiplied by 1-gamma. Projection
is applied after the shrunken correction, never to each endpoint first.
"""
import math
import numpy as np

from .joint_contribution import JointSpec, adapt_joint


def adapt_teacher(ds, raw_residual, spec, *, teacher_mix=.5, center=None,
                  contribution=None):
    if not isinstance(spec, JointSpec) or spec.target_mix != 0.:
        raise ValueError('An actual-target JointSpec is required')
    if not math.isfinite(teacher_mix) or not 0. <= teacher_mix <= 1.:
        raise ValueError('Finite teacher mixture in [0, 1] required')
    raw = np.asarray(raw_residual, float)
    result = adapt_joint(ds, raw, spec, center=center, contribution=contribution)
    if spec.representation == 'point':
        x = np.stack((np.ones_like(raw), raw), axis=-1)
    else:
        x = np.stack((np.ones_like(raw), center,
                      contribution[..., 0], -contribution[..., 1]), axis=-1)
    result['coefficient'] = (1. - teacher_mix) * result['coefficient']
    result['final_cross'] = (1. - teacher_mix) * result['final_cross']
    updated = raw + np.sum(x * result['coefficient'], axis=-1)
    result['prediction'] = np.maximum(ds['base'] + ds['scale'] * updated, 0.)
    result['teacher_mix'] = teacher_mix
    return result
