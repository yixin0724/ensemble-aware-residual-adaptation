"""Delayed joint linear correction of fixed forecast representations.

Ridge regression and conditional-expectation smoothing are existing ideas.
Realized targets remain a matched control because model amplitudes can be
biased. Coefficients are point corrections, not calibrated probabilities.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class JointSpec:
    representation: str = 'components'
    target_mix: float = .5
    half_life_days: float = 90.
    prior_support: float = 64.

    def __post_init__(self):
        if self.representation not in ('point','components'):
            raise ValueError('Unknown fixed representation')
        if not math.isfinite(self.target_mix) or not 0<=self.target_mix<=1:
            raise ValueError('Target mixture must be within [0,1]')
        for v in (self.half_life_days,self.prior_support):
            if not math.isfinite(v) or v<=0:raise ValueError('Positive finite support and half life required')


def feedback_target(residual, magnitude, target_mix):
    r=np.asarray(residual,float)
    if target_mix==0:return r
    mu=np.asarray(magnitude,float)
    if mu.shape!=r.shape+(2,) or not np.isfinite(mu).all() or np.any(mu<0):
        raise ValueError('Finite nonnegative issued conditional amplitudes required')
    proxy=np.clip(r,-1.,1.)+mu[...,0]*(r>1.)-mu[...,1]*(r< -1.)
    return (1.-target_mix)*r+target_mix*proxy


def solve_delta(gram, cross, count, prior_support):
    """RMS-scaled solve of (G + n0 diag(E[x^2])) delta = b.

Scaling the system is an equivalent linear-algebra operation. A fixed
1e-12 floor regularizes zero-support feature coordinates.
"""
    g,b,n=[np.asarray(v,float) for v in (gram,cross,count)]
    if g.shape[:-1]!=b.shape or g.shape[:-2]!=n.shape or g.shape[-1]!=g.shape[-2]:
        raise ValueError('Incompatible regression moments')
    if not all(np.isfinite(v).all() for v in (g,b,n)) or np.any(n<0):
        raise ValueError('Finite regression moments and nonnegative counts required')
    mean_square=np.divide(np.diagonal(g,axis1=-2,axis2=-1),n[...,None],
                          out=np.zeros_like(b),where=n[...,None]>0)
    rms=np.sqrt(np.maximum(mean_square,1e-12))
    matrix=g/rms[...,None]/rms[...,None,:]
    matrix=matrix+prior_support*np.eye(g.shape[-1])
    normalized=np.linalg.solve(matrix,(b/rms)[...,None])[...,0]
    result=normalized/rms
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite joint correction')
    return result


def adapt_joint(ds, raw_residual, spec, *, center=None, contribution=None, magnitude=None):
    """Release each target at target_date + 2 and return original row order."""
    if not isinstance(spec,JointSpec):raise TypeError('JointSpec required')
    raw=np.asarray(raw_residual,float)
    issue=np.asarray(ds['issue'],dtype='datetime64[D]')
    target=np.asarray(ds['target_date'],dtype='datetime64[D]')
    site=np.asarray(ds['site_index'])
    n=len(issue)
    if raw.shape!=(n,2) or not np.isfinite(raw).all() or not n:
        raise ValueError('Finite two-lead forecasts required')
    if site.shape!=(n,) or not np.issubdtype(site.dtype,np.integer) or np.any(site<0):
        raise ValueError('Nonnegative integer basin index required')
    if len(set(zip(site.tolist(),issue.astype(int).tolist())))!=n:
        raise ValueError('Duplicate issue rows')
    if not np.array_equal(target,issue[:,None]+np.array([1,7],dtype='timedelta64[D]')):
        raise ValueError('Expected D+1 and D+7 target dates')
    for k in ('y','base','scale'):
        if np.shape(ds[k])!=raw.shape:raise ValueError('Incompatible data shape')
    if not np.isfinite(ds['base']).all() or not np.isfinite(ds['scale']).all() or np.any(ds['scale']<=0):
        raise ValueError('Finite baseline and positive scale required')
    if spec.representation=='point':
        x=np.stack((np.ones_like(raw),raw),axis=-1)
    else:
        c,u=np.asarray(center,float),np.asarray(contribution,float)
        if c.shape!=raw.shape or u.shape!=raw.shape+(2,) or not np.isfinite(c).all() or not np.isfinite(u).all() or np.any(u<0):
            raise ValueError('Finite issued center and nonnegative contributions required')
        x=np.stack((np.ones_like(raw),c,u[...,0],-u[...,1]),axis=-1)
    if spec.target_mix:
        magnitude=np.asarray(magnitude,float)
        if magnitude.shape!=raw.shape+(2,) or not np.isfinite(magnitude).all() or np.any(magnitude<0):
            raise ValueError('Issued conditional magnitudes required for a proxy target')
    basins=int(site.max())+1;k=x.shape[-1]
    count=np.zeros((basins,2));gram=np.zeros((basins,2,k,k));cross=np.zeros((basins,2,k))
    maturity=target+np.timedelta64(2,'D')
    releases=[np.argsort(maturity[:,j],kind='stable') for j in range(2)]
    pointers=[0,0];release_counts=[0,0]
    order=np.argsort(issue,kind='stable')
    days,starts=np.unique(issue[order],return_index=True);stops=np.r_[starts[1:],n]
    prediction=np.empty_like(raw);coefficient=np.empty_like(x);support=np.empty_like(raw)
    last=days[0]
    for day,start,stop in zip(days,starts,stops):
        discount=math.exp(-math.log(2.)*int((day-last).astype(int))/spec.half_life_days)
        count*=discount;gram*=discount;cross*=discount
        for j in range(2):
            release_order=releases[j]
            end=int(np.searchsorted(maturity[release_order,j],day,side='right'))
            take=release_order[pointers[j]:end];pointers[j]=end
            if not len(take):continue
            if np.any(issue[take]>=day):raise AssertionError('Future-issued label released')
            age=(day-maturity[take,j]).astype(int)
            weight=np.exp(-math.log(2.)*age/spec.half_life_days)
            r=(np.asarray(ds['y'])[take,j]-np.asarray(ds['base'])[take,j])/np.asarray(ds['scale'])[take,j]
            if not np.isfinite(r).all():raise ValueError('Nonfinite matured observation')
            t=feedback_target(r,None if magnitude is None else magnitude[take,j],spec.target_mix)
            xx=x[take,j];s=site[take]
            np.add.at(count[:,j],s,weight)
            np.add.at(gram[:,j],s,weight[:,None,None]*xx[:,:,None]*xx[:,None,:])
            np.add.at(cross[:,j],s,weight[:,None]*xx*(t-raw[take,j])[:,None])
            release_counts[j]+=len(take)
        rows=order[start:stop];s=site[rows]
        delta=solve_delta(gram[s],cross[s],count[s],spec.prior_support)
        updated=raw[rows]+np.sum(x[rows]*delta,axis=-1)
        prediction[rows]=np.maximum(np.asarray(ds['base'])[rows]+np.asarray(ds['scale'])[rows]*updated,0.)
        coefficient[rows]=delta;support[rows]=count[s]
        last=day
    if not np.isfinite(prediction).all():raise FloatingPointError('Nonfinite adapted runoff')
    return dict(prediction=prediction,coefficient=coefficient,support_at_issue=support,
        final_gram=gram,final_cross=cross,final_support=count,
        released_rows_by_lead=release_counts,delays_days=[3,9],history_only_feedback=True)
