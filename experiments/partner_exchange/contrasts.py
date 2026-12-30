"""Uncertainty of successive absolute contrasts, never bootstrap ratios near zero."""
from cross import pairs, labels, sources, ROOT, LOCK, json, np, OUT, bootstrap, per, Path, write, fingerprint

d,_,_=sources();report={}
with np.load(ROOT/json.loads(LOCK.read_text())['inputs']['original_predictions']['file']) as a:
    g=np.stack([a[labels[i]]+a[labels[j]] for i,j in pairs]);iso=3*a['BR_C_isolated_matched_S']-g[0]
with np.load(OUT/'self.npz') as f,np.load(OUT/'outputs.npz') as a:
    amp=f['20261028'];c=np.stack([a[p] for p in pairs])
for j,h in enumerate('17'):
    m=d['valid'][:,j];s=d['scale'][m,j];y=d['y'][m,j];b=d['site_index'][m];u=g[:,m,j];v=c[:,m,j]
    score=lambda vals:np.mean((((vals+u)/3-y)/s)**2,axis=0)
    I,J,A=score(iso[m,j]),score(amp[m,j]),score(v)
    U=A-2*((v-v.mean(0))*(u-u.mean(0))).sum(0)/(9*14*s**2)
    delta={'self-iso':J-I,'other-self':U-J,'match-other':A-U,'match-iso':A-I,'match-self':A-J}
    ci=bootstrap(d,m,j,b,delta);matrix=json.loads(Path('audit/summary.json').read_text())['issued'][j];r=np.array(matrix['loss']);expected=[np.mean(matrix[k]) for k in ('isolated','self')]+[r[~np.eye(15,dtype=bool)].mean(),r.diagonal().mean()]
    np.testing.assert_allclose([per(b,x).mean() for x in (I,J,U,A)],expected,rtol=1e-12)
    report[h]={k:dict(delta=per(b,t).mean(),interval=ci[k][1:3]) for k,t in delta.items()};print(h,report[h])
write(OUT/'contrasts.json',dict(data=report,source=fingerprint(Path('audit/summary.json')),code=fingerprint(Path(__file__))))
