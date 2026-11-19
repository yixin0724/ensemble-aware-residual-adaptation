"""Equal-basin statistics with genuinely separate D+1/D+7 observation masks."""
import numpy as np

from runoff_response.clustered_statistics import block_counts
from runoff_response.evaluation import compare
from runoff_response.metrics import metrics

PERIODS=("all","paired","high_flow","other_flow","centre","positive","negative",
         "2009","2010","2011","2012","2013","2014")


def period_mask(ds,valid,j,period):
    keep=valid[:,j].copy()
    if period=="paired":keep &= valid.all(axis=1)
    elif period=="high_flow":keep &= ds["y"][:,j]>ds["q90"][:,j]
    elif period=="other_flow":keep &= ds["y"][:,j]<=ds["q90"][:,j]
    elif period in ("centre","positive","negative"):
        z=(ds["y"][:,j]-ds["base"][:,j])/ds["scale"][:,j]/ds["scale_info"][:,j,0]
        keep &= (np.abs(z)<=1) if period=="centre" else (z>1 if period=="positive" else z < -1)
    elif period.isdigit():keep &= ds["target_date"][:,j].astype("datetime64[Y]")==np.datetime64(period,"Y")
    elif period!="all":raise ValueError("Unknown analysis period")
    return keep


def score_predictions(ds,predictions,sites,valid,guard=None):
    rows,exclusions,lookup=[],[],{}
    for j,lead in enumerate((1,7)):
        for period in PERIODS:
            mask=period_mask(ds,valid,j,period)
            for i,site in enumerate(sites):
                take=mask&(ds["site_index"]==i)
                if int(take.sum())<20:
                    exclusions.append(dict(site=site,lead=lead,period=period,n=int(take.sum())))
                    continue
                for name,p in predictions.items():
                    values=p[take,j]
                    if not np.isfinite(values).all() or np.any(values<0):raise ValueError("Invalid scored point forecast")
                    row=dict(site=site,site_index=i,lead=lead,period=period,model=name,
                             **metrics(ds["y"][take,j],values))
                    rows.append(row);lookup[(site,lead,period,name)]=row
            if guard is not None:guard.check()
    return rows,exclusions,lookup


def bootstrap(ds,predictions,pairs,hucs,valid,*,replicates=2000,seed=20261106,block_days=90,
              coverage=.95,main_comparisons=12,guard=None):
    """Shared spatial/time draws, separate support for every forecast horizon.

    On an all-valid paired grid this has the original public helper's draw order
    and arithmetic. Missing targets are never imputed or shared across heads.
    """
    if (valid.dtype!=bool or valid.shape!=ds["y"].shape or valid.shape[1]!=2
            or replicates<2 or block_days<1 or not 0<coverage<1
            or main_comparisons<2*len(pairs) or len(set(map(tuple,pairs)))!=len(pairs)):
        raise ValueError("Invalid prespecified bootstrap settings")
    sites=np.asarray(ds["site_index"]);dates=ds["target_date"]
    if sites.min()<0 or sites.max()>=len(hucs) or not valid.any():raise ValueError("Invalid station map/support")
    if dates.dtype!=np.dtype("datetime64[D]") or np.isnat(dates).any():raise ValueError("Invalid target calendar")
    if not np.array_equal(dates,ds["issue"][:,None]+np.array([1,7],dtype="timedelta64[D]")):
        raise ValueError("Issued targets do not match D+1/D+7")
    if not np.isfinite(ds["y"][valid]).all() or np.any(ds["y"][valid]<0):raise ValueError("Invalid observed target")
    names=list(dict.fromkeys(n for pair in pairs for n in pair))
    for n in names:
        p=predictions[n]
        if p.shape!=valid.shape or not np.isfinite(p[valid]).all() or np.any(p[valid]<0):
            raise ValueError("Invalid complete comparison prediction")
    day0=dates[valid].min();days=int((dates[valid].max()-day0)/np.timedelta64(1,"D"))+1
    if block_days>days:raise ValueError("Block exceeds observed calendar")
    cube=np.zeros((len(names),len(hucs),2,days));counts=np.zeros((len(hucs),2,days))
    for j in (0,1):
        take=valid[:,j];site=sites[take];index=(dates[take,j]-day0).astype(int)
        if len(set(zip(site.tolist(),index.tolist())))!=int(take.sum()):raise ValueError("Duplicate scored day")
        counts[site,j,index]=1.
        for i,n in enumerate(names):cube[i,site,j,index]=(predictions[n][take,j]-ds["y"][take,j])**2
    active=counts.sum(axis=2)>=20
    groups=sorted({h for h,keep in zip(hucs,active.any(axis=1)) if keep})
    if len(groups)<2:raise ValueError("Require at least two active HUC groups")
    hi=np.array([groups.index(h) if h in groups else 0 for h in hucs])
    rng=np.random.default_rng(seed);samples=np.empty((replicates,len(pairs),2));missing=0
    for start in range(0,replicates,32):
        stop=min(start+32,replicates);times=[];spatial=[]
        for _ in range(start,stop):
            group=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))
            spatial.append(group[hi]);times.append(block_counts(rng,days,block_days))
        times=np.asarray(times,float);spatial=np.asarray(spatial,float)
        total=(cube.reshape(-1,days)@times.T).reshape(len(names),len(hucs),2,stop-start)
        support=(counts.reshape(-1,days)@times.T).reshape(len(hucs),2,stop-start)
        for k,(first,second) in enumerate(pairs):
            for j in (0,1):
                a,b=total[names.index(first),:,j].T,total[names.index(second),:,j].T
                weights=spatial*(support[:,j].T>0)*active[:,j]
                if np.any((a<=0)&(weights>0)) or np.any((b<=0)&(weights>0)):
                    raise ValueError("Zero resampled SSE requires a recorded analysis revision")
                if np.any(weights.sum(axis=1)==0):raise ValueError("Empty resampled support")
                logs=.5*(np.log(np.where(weights>0,a,1.))-np.log(np.where(weights>0,b,1.)))
                samples[start:stop,k,j]=np.exp((logs*weights).sum(axis=1)/weights.sum(axis=1))
        missing+=int(np.any((support<=0)&active[:,:,None],axis=(0,1)).sum())
        if guard is not None:guard.check()
    alpha=1-coverage;rows=[]
    for k,(a,b) in enumerate(pairs):
        for j,lead in enumerate((1,7)):
            value=samples[:,k,j]
            rows.append(dict(numerator=a,denominator=b,lead=lead,
                pointwise_interval=np.quantile(value,[alpha/2,1-alpha/2]).tolist(),
                bonferroni_interval=np.quantile(value,[alpha/(2*main_comparisons),1-alpha/(2*main_comparisons)]).tolist(),
                fraction_less_than_one=float((value<1).mean()),bootstrap_median=float(np.median(value))))
    return samples,dict(seed=seed,replicates=replicates,block_days=block_days,coverage=coverage,
        target_day_start=str(day0),target_days=days,huc_count=len(groups),simultaneous_comparisons=main_comparisons,
        active_by_lead=active.sum(axis=0).tolist(),replicates_with_missing_time_support=missing,
        conditional_on_issued_forecasts=True,retraining_or_resimulation=False,
        scheme="whole HUC multiplicities and common circular target-day blocks; separate horizon support",
        intervals=rows)
