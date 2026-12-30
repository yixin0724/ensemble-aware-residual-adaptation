"""Fixed high-forecast deployment policy, on the saved 60-basin test panel."""
from archive import archive, LOCK, ROOT, KEYS, np, Path, json, scores, fingerprint, write
import sys
import os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from runoff_response.clustered_statistics import block_counts
OUT=Path(os.environ.get('RUNOFF_OUTPUT', str(ROOT/'results')));P=Path(__file__).with_name('protocol.md')

def sources():
    d=archive(60);lock=json.loads(LOCK.read_text())['inputs'];co=json.loads((ROOT/lock['cohort']['file']).read_text());assert co['sites']==d['sites']
    d['huc']=np.array(co['hucs']);assert len(set(d['huc']))==4
    with np.load(ROOT/lock['original_predictions']['file']) as z:
        p=dict(N=d['mainS'],B=z['C_FiLM_CMAL'],I=z['BR_C_isolated_matched_S'],A=d['affS'],O=z['selected_strong_ordinary'])
        for k in KEYS:np.testing.assert_array_equal(z[k],d[k])
        np.testing.assert_allclose(p['B'][d['valid']],d['poolS'].mean(2)[d['valid']])
    for i in range(60):
        for k in ('q90','scale'):assert not np.ptp(d[k][d['site_index']==i],axis=0).any()
    high=p['B']>np.maximum(d['scale'],d['q90'])
    for m in ('NB','NI','AB','IB'):p[m]=np.where(high,p[m[0]],p[m[1]])
    return d,p,high

def per(b,v):return np.bincount(b,weights=v)/np.bincount(b)

def loss(p,y,s):return np.stack([((p-y)/s)**2,(p-y)**2,abs(p-y)])

def metrics(d,j,p,high,start):
    m=d['valid'][:,j]&(d['issue']>=np.datetime64(f'{start}-01-01'));b=d['site_index'][m];s=d['scale'][m,j];y=d['y'][m,j];t=d['q90'][m,j];obs=y>t;on=high[m,j]
    z={};site={};a={};events={};gains={};years=d['issue'][m].astype('datetime64[Y]').astype(int)+1970
    for k,v in p.items():
        x=v[m,j];assert np.isfinite(x).all() and x.min()>=0
        a[k]=loss(x,y,s);site[k]=np.stack([per(b,u) for u in a[k]]);z[k]=site[k].mean(1)
        np.testing.assert_allclose(z[k],scores(b,y,s,x),rtol=1e-12)
        events[k]=dict(miss=int(((x<=t)&obs).sum()),false=int(((x>t)&~obs).sum()),high_scores=scores(b[obs],y[obs],s[obs],x[obs]))
    for key,ref in [('NB',k) for k in p if k!='NB']+[('N','I'),('N','O'),('N','A'),('N','B'),('AB','A'),('IB','I')]:
        annual=[];diff=site[key]-site[ref]
        for yr in range(start,2015):
            u=years==yr
            mean=lambda k:np.array([np.nanmean(per(b[u],v[u])) for v in a[k]])
            annual.append(100*(1-mean(key)/mean(ref)))
        loo=-100*(diff.sum(1)[:,None]-diff)/(site[ref].sum(1)[:,None]-site[ref]);regions=[]
        for r in sorted(set(d['huc'])):
            v=d['huc']!=r;regions.append(-100*diff[:,v].mean(1)/site[ref][:,v].mean(1))
        gains[key+'-'+ref]=dict(pct=100*(1-z[key]/z[ref]),win=(diff< -1.e-12).sum(1),annual=annual,min_loo=loo.min(1),min_huc=np.min(regions,0))
    return dict(scores=z,gain=gains,n=int(m.sum()),events=events,actual_high=int(obs.sum()),activated=int(on.sum()),high_activated=int((on&obs).sum()))


def intervals(d,p,j):
    # Same seed, origin, support and draw order as the manuscript. Sum day blocks by cumulative sums.
    m=d['valid'][:,j];b=d['site_index'][m];y=d['y'][m,j];s=d['scale'][m,j]
    valid_dates=d['target_date'][d['valid']];first=valid_dates.min();days=int((valid_dates.max()-first).astype(int))+1
    ix=(d['target_date'][m,j]-first).astype(int);assert len(np.unique(b*days+ix))==len(b)
    rng=np.random.default_rng(20261112);h,region=np.unique(d['huc'],return_inverse=True);draws=10000
    comparisons=[('NB','N',2),('NB','N',0),('NB','I',0),('NB','AB',0),('N','I',0),('N','O',0)]
    err={k:loss(x[m,j],y,s) for k,x in p.items()};data=np.zeros((len(comparisons)+1,60,days));data[0,b,ix]=1
    for i,(k,r,l) in enumerate(comparisons,1):data[i,b,ix]=err[k][l]-err[r][l]
    res=[]
    for start in range(0,draws,50):
        wt=[];wg=[]
        for _ in range(50):
            wg.append(np.bincount(rng.integers(len(h),size=len(h)),minlength=len(h))[region]);wt.append(block_counts(rng,days,90))
        total=(data.reshape(-1,days)@np.asarray(wt,float).T).reshape(len(data),60,50);n=total[0];w=np.array(wg).T*(n>0);assert w.sum(0).min()>0
        res.append(((total[1:]/np.maximum(1,n))*w).sum(1)/w.sum(0))
    out={}
    for (k,r,l),v in zip(comparisons,np.hstack(res)):
        family=4 if k=='N' else 8;q=.025/family
        out[f'{k}-{r}-{l}']=np.quantile(v,[q,.025,.975,1-q])
    return out

if __name__=='__main__':
    d,p,high=sources();results={}
    for j,h in enumerate((1,7)):
        r={yr:metrics(d,j,p,high,yr) for yr in [2009,2011]};r['ci']=intervals(d,p,j);results[h]=r
        print(h,r[2009]['activated'],r[2009]['events']['NB'],r[2009]['events']['N']);print('ci',r['ci'])
        for k,v in r[2009]['gain'].items():print(k,np.round(v['pct'],4),v['win'],np.round(v['min_loo'],3))
    write(OUT/'gate.json',dict(results=results,protocol=fingerprint(P),code=fingerprint(Path(__file__)),inputs=d['files']))
