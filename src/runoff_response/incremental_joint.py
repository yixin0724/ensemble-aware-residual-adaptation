"""Nested point correction and conditional tail increments.

Ordinary block ridge and current-query penalties are existing tools. This
module separates the point path from residualized extra tail coordinates;
no hydrological or independent-noise interpretation is implied.
"""
from dataclasses import dataclass
import math
import numpy as np
from .joint_contribution import JointSpec, feedback_target


@dataclass(frozen=True)
class IncrementSpec:
    mode: str = 'contrast_forward'
    target: str = 'half_proxy'
    half_life_days: float = 90.
    point_prior_support: float = 64.
    contrast_prior_support: float = 64.

    def __post_init__(self):
        JointSpec('point',0.,self.half_life_days,self.point_prior_support)
        if not math.isfinite(self.contrast_prior_support) or self.contrast_prior_support<=0:
            raise ValueError('Positive finite contrast support required')
        if self.mode not in ('full','full_forward','contrast_forward'):
            raise ValueError('Unknown increment mode')
        if self.target not in ('actual','half_proxy','teacher'):
            raise ValueError('Unknown matured target')


def solve_incremental(gram,cross,count,query,point_prior_support,contrast_prior_support,mode):
    g,b,n,x=[np.asarray(v,float) for v in (gram,cross,count,query)]
    if g.shape[:-1]!=b.shape or g.shape[:-2]!=n.shape or x.shape!=b.shape or x.shape[-1]!=4:
        raise ValueError('Expected four compatible point/contrast coordinates')
    if not all(np.isfinite(v).all() for v in (g,b,n,x)) or np.any(n<0):
        raise ValueError('Finite moments and nonnegative support required')
    ms=np.divide(np.diagonal(g,axis1=-2,axis2=-1),n[...,None],out=np.zeros_like(b),where=n[...,None]>0)
    rms=np.sqrt(np.maximum(ms,1e-12))
    v=g/rms[...,None]/rms[...,None,:]+np.diag([point_prior_support]*2+[contrast_prior_support]*2)
    bb=b/rms; qq=x/rms; a=qq[...,:2]; z=qq[...,2:]
    aa=v[...,:2,:2]; az=v[...,:2,2:]; za=v[...,2:,:2]
    rhs=np.concatenate((bb[...,:2,None],az,a[...,None]),axis=-1)
    solved=np.linalg.solve(aa,rhs)
    mean=solved[...,0]; projection=solved[...,1:3]; inverse_query=solved[...,3]
    schur=v[...,2:,2:]-np.matmul(za,projection)
    residual_cross=bb[...,2:]-np.matmul(za,mean[...,None])[...,0]
    residual_query=z-np.matmul(a[...,None,:],projection)[...,0,:]
    second=np.linalg.solve(schur,np.stack((residual_cross,residual_query),axis=-1))
    beta=second[...,0]
    ell_a=np.sum(a*inverse_query,axis=-1)
    ell_z=np.sum(residual_query*second[...,1],axis=-1)
    if np.any(ell_a < -1e-8) or np.any(ell_z < -1e-8):
        raise FloatingPointError('Negative block leverage')
    ell_a=np.maximum(ell_a,0.);ell_z=np.maximum(ell_z,0.)
    point=np.sum(a*mean,axis=-1);extra=np.sum(residual_query*beta,axis=-1)
    if mode=='full':
        shrink=np.ones_like(point);pred=point+extra
        left=mean-np.matmul(projection,beta[...,None])[...,0];right=beta
        point_used=point;extra_used=extra;leverage=ell_a+ell_z
    elif mode=='full_forward':
        shrink=1./(1.+ell_a+ell_z);pred=(point+extra)*shrink
        left=(mean-np.matmul(projection,beta[...,None])[...,0])*shrink[...,None]
        right=beta*shrink[...,None];point_used=point*shrink;extra_used=extra*shrink;leverage=ell_a+ell_z
    elif mode=='contrast_forward':
        shrink=1./(1.+ell_z);pred=point+extra*shrink
        right=beta*shrink[...,None];left=mean-np.matmul(projection,right[...,None])[...,0]
        point_used=point;extra_used=extra*shrink;leverage=ell_z
    else:
        raise ValueError('Unknown increment mode')
    coefficient=np.concatenate((left,right),axis=-1)/rms
    if not all(np.isfinite(v).all() for v in (pred,coefficient,leverage,shrink,point_used,extra_used)):
        raise FloatingPointError('Nonfinite incremental correction')
    return pred,coefficient,leverage,shrink,point_used,extra_used


def adapt_incremental(ds, raw_residual, spec, *, center=None, contribution=None,
                    magnitude=None, guard=None):
    if not isinstance(spec,IncrementSpec):
        raise TypeError('IncrementSpec required')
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
    u=np.asarray(contribution,float)
    if u.shape!=raw.shape+(2,) or not np.isfinite(u).all() or np.any(u<0):
        raise ValueError('Finite issued nonnegative tail contributions required')
    x=np.stack((np.ones_like(raw),raw,u[...,0],-u[...,1]),axis=-1)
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
    point_correction=np.empty_like(raw);contrast_correction=np.empty_like(raw)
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
        change,delta,ell,alpha,point,extra = solve_incremental(gram[s],cross[s],count[s],x[rows],spec.point_prior_support,spec.contrast_prior_support,spec.mode)
        prediction[rows] = np.maximum(ds['base'][rows]+ds['scale'][rows]*(raw[rows]+change),0.)
        coefficient[rows]=delta; support[rows]=count[s]; leverage[rows]=ell; shrink[rows]=alpha
        point_correction[rows]=point;contrast_correction[rows]=extra
        last=day
        if guard is not None and day_index%64==0:
            guard.check()
    if not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite incremental forecast')
    return dict(prediction=prediction,coefficient=coefficient,support_at_issue=support,
        query_leverage=leverage,query_shrink=shrink,final_gram=gram,final_cross=cross,
        final_support=count,released_rows_by_lead=released,delays_days=[3,9],
        history_only_feedback=True,query_equivalent_coefficients=True,point_correction=point_correction,contrast_correction=contrast_correction)
