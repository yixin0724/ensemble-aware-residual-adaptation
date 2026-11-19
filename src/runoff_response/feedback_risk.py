"""Causal, delayed-feedback risk aggregation of frozen point forecasts.

The hierarchy is an experimental construction. Ordinary dynamic weighting,
static conditional weighting and bias correction are explicit controls.
"""
import itertools
import numpy as np


def simplex_risk(matrix, prior=None, ridge=0.):
    """Batch convex quadratic minimization by all nonempty active supports."""
    g=np.asarray(matrix,dtype=float)
    if g.ndim!=3 or g.shape[1]!=g.shape[2] or not 2<=g.shape[1]<=4:
        raise ValueError('Expected a batch of two- to four-model risk matrices')
    n,k,_=g.shape
    scale=np.maximum(np.trace(g,axis1=1,axis2=2)/k,1e-12)
    g=(g+g.transpose(0,2,1))/2/scale[:,None,None]
    g=g+(ridge+1e-10)*np.eye(k)[None]
    if prior is None:prior=np.full((n,k),1/k)
    if prior.shape!=(n,k):raise ValueError('Prior dimensions differ')
    b=ridge*prior
    best=np.full(n,np.inf);answer=np.zeros((n,k))
    for size in range(1,k+1):
        for support in itertools.combinations(range(k),size):
            ix=np.array(support)
            block=g[:,ix][:,:,ix]
            rhs=np.stack((b[:,ix],np.ones((n,size))),axis=-1)
            solved=np.linalg.solve(block,rhs)
            v,u=solved[:,:,0],solved[:,:,1]
            candidate=v-((v.sum(axis=1)-1)/u.sum(axis=1))[:,None]*u
            valid=np.min(candidate,axis=1)>=-1e-9
            w=np.zeros((n,k));w[:,ix]=np.maximum(candidate,0)
            w/=np.maximum(w.sum(axis=1,keepdims=True),1e-30)
            risk=np.einsum('bi,bij,bj->b',w,g,w)-2*np.einsum('bi,bi->b',b,w)
            take=valid&(risk<best)
            answer[take]=w[take];best[take]=risk[take]
    if not np.isfinite(answer).all() or not np.allclose(answer.sum(axis=1),1.,atol=1e-10):
        raise FloatingPointError('Convex risk solve failed')
    return answer


def inputs(ds,prediction,target):
    if prediction.ndim!=3 or prediction.shape[:2]!=(len(ds['y']),2):
        raise ValueError('Expected row, lead, expert predictions')
    p=prediction[:,target,:]
    return np.column_stack((p.mean(axis=1)/ds['scale'][:,target],np.ptp(p,axis=1)/ds['scale'][:,target]))


def state_boundaries(ds,prediction,target,sites):
    x=inputs(ds,prediction,target);result=np.empty((sites,3))
    for si in range(sites):
        group=x[ds['site_index']==si]
        if len(group)<20:raise ValueError('Insufficient initialization state data')
        result[si,:2]=np.quantile(group[:,0],[.5,.9])
        result[si,2]=np.median(group[:,1])
    return result


def states(ds,prediction,target,boundaries):
    x=inputs(ds,prediction,target);cut=boundaries[ds['site_index']]
    flow=(x[:,0]>cut[:,0]).astype(int)+(x[:,0]>cut[:,1]).astype(int)
    return 2*flow+(x[:,1]>cut[:,2])


class Moments:
    def __init__(self,sites,experts):
        self.g=np.zeros((sites,6,experts,experts));self.m=np.zeros((sites,6,experts))
        self.n=np.zeros((sites,6))
        self.pg=np.zeros((6,experts,experts));self.pn=np.zeros(6)

    def decay(self,factor):
        for value in (self.g,self.m,self.n,self.pg,self.pn):value*=factor

    def update(self,site,cell,error,weight):
        weighted=weight[:,None,None]*error[:,:,None]*error[:,None,:]
        np.add.at(self.g,(site,cell),weighted)
        np.add.at(self.m,(site,cell),weight[:,None]*error)
        np.add.at(self.n,(site,cell),weight)
        np.add.at(self.pg,cell,weighted);np.add.at(self.pn,cell,weight)

    def matrices(self,site,cell,kind):
        overall=self.g[site].sum(axis=1)/np.maximum(self.n[site].sum(axis=1),1e-20)[:,None,None]
        if kind in ('global','inverse','exponential','bias_mix','bias_cmal'):return overall
        count=self.n[site,cell]
        local=self.g[site,cell]/np.maximum(count,1e-20)[:,None,None]
        fallback=overall
        if kind in ('hierarchy','static_hierarchy'):
            pcount=self.pn[cell]
            pooled=self.pg[cell]/np.maximum(pcount,1e-20)[:,None,None]
            numer=np.trace(overall,axis1=1,axis2=2)
            denom=np.maximum(np.trace(pooled,axis1=1,axis2=2),1e-20)
            pooled=pooled*(numer/denom)[:,None,None]
            beta=pcount/(pcount+40)
            fallback=beta[:,None,None]*pooled+(1-beta[:,None,None])*overall
        elif kind!='local':raise ValueError(kind)
        alpha=count/(count+20)
        return alpha[:,None,None]*local+(1-alpha[:,None,None])*fallback

    def bias(self,site):
        return self.m[site].sum(axis=1)/np.maximum(self.n[site].sum(axis=1),1e-20)[:,None]


def simulate(history,hp,current,cp,target,boundaries,configuration,guard=None,max_days=None):
    """Every update is sorted by the true target date plus two days, across sites."""
    sites=len(boundaries);experts=cp.shape[2]
    hcell=states(history,hp,target,boundaries);ccell=states(current,cp,target,boundaries)
    first=current['issue'].min().astype('datetime64[D]').astype(int)
    mature=np.concatenate((history['target_date'][:,target],current['target_date'][:,target])).astype('datetime64[D]').astype(int)+2
    if mature[:len(hp)].max()>first:raise ValueError('Initialization includes unavailable labels')
    si=np.concatenate((history['site_index'],current['site_index']))
    cell=np.concatenate((hcell,ccell))
    scale=np.concatenate((history['scale'][:,target],current['scale'][:,target]))
    forecasts=np.concatenate((hp[:,target],cp[:,target]))
    observed=np.concatenate((history['y'][:,target],current['y'][:,target]))
    # This array is a stored observation source, not a feature. Read errors only
    # for indices released by the maturity queue below.
    ordered=np.lexsort((si,mature));times=mature[ordered]
    prior=Moments(sites,experts)
    he=(hp[:,target]-history['y'][:,target,None])/history['scale'][:,target,None]
    prior.update(history['site_index'],hcell,he,np.ones(len(hp)))
    all_sites=np.arange(sites)
    w0=simplex_risk(prior.matrices(all_sites,np.zeros(sites,dtype=int),'global'))
    kind=configuration['kind'];half=configuration.get('half_life',120)
    moments=Moments(sites,experts)
    issue=current['issue'].astype('datetime64[D]').astype(int)
    dates=np.unique(issue)
    if max_days is not None:dates=dates[:max_days]
    out=np.full(len(cp),np.nan);last=first;pointer=0;count=0
    max_read_maturity=None
    for date in dates:
        if kind!='static_hierarchy':
            moments.decay(np.exp2(-(date-last)/half))
            end=int(np.searchsorted(times,date,side='right'));ready=ordered[pointer:end]
            if len(ready):
                # Time decay is applied at the feedback's actual maturity date,
                # including calendar gaps and the initialization year.
                age_weight=np.exp2(-(date-mature[ready])/half)
                errors=(forecasts[ready]-observed[ready,None])/scale[ready,None]
                moments.update(si[ready],cell[ready],errors,age_weight)
                max_read_maturity=int(mature[ready].max())
                assert max_read_maturity<=date
            pointer=end
        active=prior if kind=='static_hierarchy' else moments
        ix=np.flatnonzero(issue==date)
        station=current['site_index'][ix];which=ccell[ix]
        if len(np.unique(station))!=len(station):raise ValueError('Duplicate basin/issue')
        if kind.startswith('bias_'):
            weights=w0[station] if kind=='bias_mix' else np.tile(np.eye(experts)[2],(len(ix),1))
            q=np.sum(weights*cp[ix,target],axis=1)
            correction=np.sum(weights*active.bias(station),axis=1)*current['scale'][ix,target]
            q=np.maximum(0,q-configuration['strength']*correction)
        else:
            g=active.matrices(station,which,kind)
            if kind=='inverse':
                diagonal=np.maximum(np.diagonal(g,axis1=1,axis2=2),1e-10)
                weights=1/diagonal;weights/=weights.sum(axis=1,keepdims=True)
            elif kind=='exponential':
                loss=np.diagonal(active.g[station].sum(axis=1),axis1=1,axis2=2)
                logits=-configuration['learning_rate']*loss
                logits-=logits.max(axis=1,keepdims=True)
                weights=np.exp(logits);weights/=weights.sum(axis=1,keepdims=True)
            else:weights=simplex_risk(g,w0[station],configuration['ridge'])
            q=np.einsum('bi,bi->b',weights,cp[ix,target])
        if not np.isfinite(q).all() or q.min()<0:raise FloatingPointError('Invalid updated point forecast')
        out[ix]=q;last=date;count+=len(ix)
        if guard:guard.check()
    mask=np.isfinite(out)
    return out,dict(rows=int(mask.sum()),days=len(dates),updated_feedback=pointer,
                    maximum_read_maturity=max_read_maturity,causal_calendar_queue=True)


def fixed_forecast(history,hp,current,cp,target,boundaries):
    k=cp.shape[2];m=Moments(len(boundaries),k)
    error=(hp[:,target]-history['y'][:,target,None])/history['scale'][:,target,None]
    m.update(history['site_index'],states(history,hp,target,boundaries),error,np.ones(len(hp)))
    all_sites=np.arange(len(boundaries));w=simplex_risk(m.matrices(all_sites,all_sites*0,'global'))
    return np.einsum('bi,bi->b',w[current['site_index']],cp[:,target]),w
