"""Mature-label regression with ordinary scale floors or current-query penalty.

The forward penalty is the existing nonlinear online ridge idea. With
delayed labels and forgetting we use its algebra, not its original regret
guarantee. Returned coefficients precede the query-specific penalty.
"""
from dataclasses import dataclass
import math
import numpy as np
from .joint_contribution import JointSpec, feedback_target


@dataclass(frozen=True)
class SupportSpec:
    representation: str = 'components'
    regularizer: str = 'forward'
    target: str = 'half_proxy'
    half_life_days: float = 90.
    prior_support: float = 64.

    def __post_init__(self):
        JointSpec(self.representation, 0., self.half_life_days, self.prior_support)
        if self.regularizer not in ('history','unit_floor','forward'):
            raise ValueError('Unknown regression regularizer')
        if self.target not in ('actual','half_proxy','teacher'):
            raise ValueError('Unknown matured target')


def solve_supported(gram, cross, count, query, prior_support, regularizer):
    g,b,n,x = [np.asarray(v,float) for v in (gram,cross,count,query)]
    if g.shape[:-1] != b.shape or g.shape[:-2] != n.shape or x.shape != b.shape:
        raise ValueError('Incompatible regression moments or query')
    if not all(np.isfinite(v).all() for v in (g,b,n,x)) or np.any(n<0):
        raise ValueError('Finite moments and nonnegative support required')
    if regularizer not in ('history','unit_floor','forward'):
        raise ValueError('Unknown regression regularizer')
    floor = 1. if regularizer=='unit_floor' else 1e-12
    ms = np.divide(np.diagonal(g,axis1=-2,axis2=-1),n[...,None],
                   out=np.zeros_like(b),where=n[...,None]>0)
    rms = np.sqrt(np.maximum(ms,floor))
    matrix = g/rms[...,None]/rms[...,None,:] + prior_support*np.eye(g.shape[-1])
    rhs = np.stack((b/rms,x/rms),axis=-1)
    solution = np.linalg.solve(matrix,rhs)
    delta = solution[...,0]/rms
    leverage = np.sum((x/rms)*solution[...,1],axis=-1)
    if np.any(leverage < -1e-9):
        raise FloatingPointError('Negative query leverage in a positive definite system')
    leverage = np.maximum(leverage,0.)
    shrink = 1./(1.+leverage) if regularizer=='forward' else np.ones_like(leverage)
    correction = np.sum(x*delta,axis=-1)*shrink
    if not all(np.isfinite(v).all() for v in (delta,leverage,shrink,correction)):
        raise FloatingPointError('Nonfinite supported correction')
    return correction,delta,leverage,shrink


def adapt_supported(ds, raw_residual, spec, *, center=None, contribution=None,
                    magnitude=None, guard=None):
    if not isinstance(spec,SupportSpec):
        raise TypeError('SupportSpec required')
    raw = np.asarray(raw_residual,float)
    issue = np.asarray(ds['issue'],dtype='datetime64[D]')
    target = np.asarray(ds['target_date'],dtype='datetime64[D]')
    site = np.asarray(ds['site_index']); nrows = len(issue)
    if raw.shape != (nrows,2) or not nrows or not np.isfinite(raw).all():
        raise ValueError('Finite two-lead forecasts required')
    if site.shape!=(nrows,) or not np.issubdtype(site.dtype,np.integer) or np.any(site<0):
        raise ValueError('Nonnegative integer basin index required')
    if len(set(zip(site.tolist(),issue.astype(int).tolist())))!=nrows:
        raise ValueError('Duplicate basin/issue pairs')
    if not np.array_equal(target,issue[:,None]+np.array([1,7],dtype='timedelta64[D]')):
        raise ValueError('Expected D+1 and D+7 target dates')
    for k in ('y','base','scale'):
        if np.shape(ds[k])!=raw.shape:
            raise ValueError('Incompatible data shape')
    if not np.isfinite(ds['base']).all() or not np.isfinite(ds['scale']).all() or np.any(ds['scale']<=0):
        raise ValueError('Finite baseline and positive scale required')
    if spec.representation=='point':
        x = np.stack((np.ones_like(raw),raw),axis=-1)
    else:
        c,u = np.asarray(center,float),np.asarray(contribution,float)
        if c.shape!=raw.shape or u.shape!=raw.shape+(2,) or not np.isfinite(c).all() or not np.isfinite(u).all() or np.any(u<0):
            raise ValueError('Finite center and nonnegative contributions required')
        x = np.stack((np.ones_like(raw),c,u[...,0],-u[...,1]),axis=-1)
    if spec.target=='half_proxy':
        magnitude = np.asarray(magnitude,float)
        if magnitude.shape!=raw.shape+(2,) or not np.isfinite(magnitude).all() or np.any(magnitude<0):
            raise ValueError('Finite nonnegative issued magnitudes required')
    basins = int(site.max())+1; k = x.shape[-1]
    count = np.zeros((basins,2)); gram = np.zeros((basins,2,k,k)); cross = np.zeros((basins,2,k))
    maturity = target+np.timedelta64(2,'D')
    releases = [np.argsort(maturity[:,j],kind='stable') for j in range(2)]
    pointers = [0,0]; released = [0,0]
    order = np.argsort(issue,kind='stable')
    days,starts = np.unique(issue[order],return_index=True); stops = np.r_[starts[1:],nrows]
    prediction = np.empty_like(raw); coefficient = np.empty_like(x)
    support = np.empty_like(raw); leverage = np.empty_like(raw); shrink = np.empty_like(raw)
    last = days[0]
    for day_index,(day,start,stop) in enumerate(zip(days,starts,stops)):
        discount = math.exp(-math.log(2.)*int((day-last).astype(int))/spec.half_life_days)
        count*=discount; gram*=discount; cross*=discount
        for j in (0,1):
            release_order = releases[j]
            end = int(np.searchsorted(maturity[release_order,j],day,side='right'))
            take = release_order[pointers[j]:end]; pointers[j]=end
            if not len(take):
                continue
            if np.any(issue[take]>=day):
                raise AssertionError('Future-issued target released')
            weight = np.exp(-math.log(2.)*(day-maturity[take,j]).astype(int)/spec.half_life_days)
            r = (np.asarray(ds['y'])[take,j]-np.asarray(ds['base'])[take,j])/np.asarray(ds['scale'])[take,j]
            if not np.isfinite(r).all():
                raise ValueError('Nonfinite matured label')
            if spec.target=='half_proxy':
                t = feedback_target(r,magnitude[take,j],.5)
            elif spec.target=='teacher':
                t = .5*r+.5*raw[take,j]
            else:
                t = r
            xx = x[take,j]; s = site[take]
            np.add.at(count[:,j],s,weight)
            np.add.at(gram[:,j],s,weight[:,None,None]*xx[:,:,None]*xx[:,None,:])
            np.add.at(cross[:,j],s,weight[:,None]*xx*(t-raw[take,j])[:,None])
            released[j]+=len(take)
        rows = order[start:stop]; s = site[rows]
        change,delta,ell,alpha = solve_supported(gram[s],cross[s],count[s],x[rows],spec.prior_support,spec.regularizer)
        prediction[rows] = np.maximum(ds['base'][rows]+ds['scale'][rows]*(raw[rows]+change),0.)
        coefficient[rows]=delta; support[rows]=count[s]; leverage[rows]=ell; shrink[rows]=alpha
        last=day
        if guard is not None and day_index%64==0:
            guard.check()
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite supported forecast')
    return dict(prediction=prediction,coefficient=coefficient,support_at_issue=support,
        query_leverage=leverage,query_shrink=shrink,final_gram=gram,final_cross=cross,
        final_support=count,released_rows_by_lead=released,delays_days=[3,9],
        history_only_feedback=True,coefficients_before_query_penalty=True)
