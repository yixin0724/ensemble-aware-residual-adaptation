"""Row = deployment context; column = the two backgrounds used for fitting C."""
from gate import sources, per, loss, block_counts
from archive import LOCK,ROOT,KEYS,Path,np,json,fingerprint,write
from itertools import combinations

OUT=Path('results');labels=dict(F='N_FiLM',C='N_CMAL',H='N_Huber',M='N_MSE',T='TiDE_S',L='LSTM_S')
pairs=[''.join(x) for x in combinations(labels,2)]

def bootstrap(d,m,j,b,rows):
    valid=d['target_date'][d['valid']];days=int((valid.max()-valid.min()).astype(int))+1
    ix=(d['target_date'][m,j]-valid.min()).astype(int);n=len(rows)
    blob=np.zeros((n+1,60,days));blob[0,b,ix]=1;blob[1:,b,ix]=list(rows.values())
    rng=np.random.default_rng(20261112);h,region=np.unique(d['huc'],return_inverse=True);draws=[]
    for _ in range(100):
        wg=[];wt=[]
        for i in range(100):
            wg.append(np.bincount(rng.integers(len(h),size=len(h)),minlength=len(h))[region]);wt.append(block_counts(rng,days,90))
        v=(blob.reshape(-1,days)@np.asarray(wt,float).T).reshape(n+1,60,100);w=np.array(wg).T*(v[0]>0)
        draws.append((v[1:]/np.maximum(1,v[0])*w).sum(1)/w.sum(0))
    return {k:np.quantile(r,[.003125,.025,.975,.996875]) for k,r in zip(rows,np.hstack(draws))}


def evaluate(d,j,state,orig,C,co):
    suf='' if state=='S' else '_F';m=d['valid'][:,j];s=d['scale'][m,j];y=d['y'][m,j];b=d['site_index'][m];K=np.maximum(s,d['q90'][m,j])
    old=lambda k:orig[k][m,j]
    base=old('N_C'+suf);iso=3*old('BR_C_isolated_matched_'+state)-old('N_FiLM'+suf)-old('N_CMAL'+suf)
    assert iso.min()>-1e-9
    cc=np.stack([C[p][m,j] for p in pairs]);g=np.stack([old(labels[p[0]]+suf)+old(labels[p[1]]+suf) for p in pairs]);rows={};matrix=[];diag={}
    aggregate={};mean=lambda x:np.array([per(b,t).mean() for t in x]);annual=d['issue'][m].astype('datetime64[Y]').astype(int)+1970
    for i,p in enumerate(pairs):
        f1,f2=[old(labels[k]+suf) for k in p];aff=np.maximum(0,np.c_[base,f1,f2,s]@co[p][j]);pred=(cc[i]+g[i])/3;zero=(base+g[i])/3
        if i==0:
            np.testing.assert_allclose(aff,d['aff'+state][m,j],atol=1e-10);np.testing.assert_allclose(pred,d['main'+state][m,j],atol=1e-11)
        selected=np.where(zero>K,pred,zero)
        refs=dict(isolated=(iso+g[i])/3,initial=zero,affine=aff,original=(cc[0]+g[i])/3,selective=selected)
        a=loss(pred,y,s);values={k:loss(x,y,s) for k,x in refs.items()};L=mean(a)
        diffs=np.stack([loss((c+g[i])/3,y,s) for c in cc]);matrix.append([mean(q) for q in diffs]);values['other']=(diffs.sum(0)-a)/(len(cc)-1)
        values['disjoint']=diffs[[not bool(set(k)&set(p)) for k in pairs]].mean(0)
        for k,v in dict(values,match=a).items():
            aggregate.setdefault(k,np.zeros_like(v));aggregate[k]+=v/len(pairs)
        z={}
        for k,v in values.items():
            score=mean(v);st=np.stack([per(b,u) for u in a-v]);z[k]=dict(scores=score,pct=100*(1-L/score),wins=(st< -1.e-12).sum(1))
        rows[p]=dict(scores=L,refs=z,gate_gain=100*(1-mean(values['selective'])/L))
    # Mean wrong-minus-matched squared loss equals -2 times the between-context sample covariance.
    expected=-2*np.sum((cc-cc.mean(0))*(g-g.mean(0)),axis=0)/(9*s**2*(len(pairs)-1))
    np.testing.assert_allclose(expected,aggregate['other'][0]-aggregate['match'][0],atol=1.e-10,rtol=1.e-9)
    cov={};diffs={}
    for k,v in aggregate.items():
        if k=='match':continue
        raw=aggregate['match']-v;st=per(b,raw[0]);diag[k]=dict(pct=100*(1-mean(aggregate['match'])/mean(v)),delta=mean(raw),win=int((st<0).sum()),
            annual=[per(b[annual==u],raw[0][annual==u]).mean() if len(set(b[annual==u]))==60 else np.nanmean(per(b[annual==u],raw[0][annual==u])) for u in range(2009,2015)])
        if k in ['isolated','other','initial','affine']:diffs[k]=raw[0]
    if state=='S':cov=bootstrap(d,m,j,b,diffs)
    print(state,j+1,flush=True)
    for k in diag:
        a=np.array([r['refs'][k]['pct'] for r in rows.values()]);print(k,'pos',(a>1e-9).sum(0),'median',np.round(np.median(a,0),3),'range',np.round([a[:,0].min(),a[:,0].max()],3),'pooled',np.round(diag[k]['pct'],4),'ci',np.round(cov.get(k,[]),6))
    return dict(rows=rows,loss_matrix=matrix,summary=diag,intervals=cov)

if __name__=='__main__':
    d,_,_=sources();meta=json.loads((OUT/'outputs.json').read_text());assert meta['digest']==fingerprint(OUT/'outputs.npz');data={}
    with np.load(ROOT/json.loads(LOCK.read_text())['inputs']['original_predictions']['file']) as f,np.load(OUT/'outputs.npz') as c:
        for k in KEYS:
            for z in (f,c):np.testing.assert_array_equal(d[k],z[k])
        forecasts={k:f[k] for k in f if k.startswith(('N_','TiDE_S','LSTM_S','BR_C_isolated_matched'))};C={p:c[p] for p in pairs}
    co={p:np.array(json.loads((OUT/f'fit-{p}.json').read_text())['affine']) for p in pairs}
    for state in ('S','F'):data[state]={h:evaluate(d,j,state,forecasts,C,co) for j,h in enumerate((1,7))}
    write(OUT/'cross.json',dict(data=data,pairs=pairs,labels=labels,inputs=d['files'],source=meta['digest'],protocol=fingerprint(Path('docs/protocol.md')),code=fingerprint(Path(__file__))))
