"""Forecast-only worst assignment cost, then independently verify with realized losses."""
from scipy.optimize import linear_sum_assignment
from cross import np,labels,pairs,OUT,ROOT,LOCK,json,Path,sources,write,fingerprint


def limits(g,c,s,b):
    w=1/(np.bincount(b)[b]*len(set(b)));u=(g-g.mean(0))/s;v=(c-c.mean(0))/s
    k=(2/9)*(u*w)@v.T
    permit=np.array([[set(p).isdisjoint(q) for q in pairs] for p in pairs]);out={};idx=np.arange(len(c))
    for mode,ok in [('any',np.ones_like(permit)),('disjoint',permit)]:
        for sign in [-1,1]:
            _,r=linear_sum_assignment(np.where(ok,sign*k,np.inf));assert ok[idx,r].all()
            out[mode+('max' if sign<0 else 'min')]=dict(perm=r,delta=np.mean(k[idx,r]-k[idx,idx]))
    out['varying_max']=(2/9)*np.mean(np.sort(u,axis=0)*np.sort(v,axis=0)-u*v,axis=0)@w
    out['mismatch']=(k.sum()-k.trace())/(len(c)*(len(c)-1))-k.trace()/len(c)
    return out

if __name__=='__main__':
    d,_,_=sources();prior=json.loads((OUT/'cross.json').read_text());out={}
    with np.load(ROOT/json.loads(LOCK.read_text())['inputs']['original_predictions']['file']) as a,np.load(OUT/'outputs.npz') as z:
        bank={k:a[k] for k in a if k.startswith(('N_','TiDE_S','LSTM_S'))};cc=np.stack([z[p] for p in pairs])
    for state,tag in [('S',''),('F','_F')]:
        for j,h in enumerate('17'):
            mask=d['valid'][:,j];s=d['scale'][mask,j];b=d['site_index'][mask];c=cc[:,mask,j];g=np.stack([bank[labels[p]+tag][mask,j]+bank[labels[q]+tag][mask,j] for p,q in pairs]);r=limits(g,c,s,b)
            # From here on, use observed flows and realized loss table for validation and scale.
            t=prior['data'][state][h];m=np.array(t['loss_matrix'])[:,:,0];diag=m.trace()/15;gap=-t['summary']['isolated']['delta'][0];w=1/(np.bincount(b)[b]*60);y=d['y'][mask,j]
            np.testing.assert_allclose(r['mismatch'],-t['summary']['other']['delta'][0],atol=1e-12)
            for key,val in r.items():
                if not isinstance(val,dict):continue
                direct=m[np.arange(15),val['perm']].mean()-diag;np.testing.assert_allclose(val['delta'],direct,atol=1e-12)
                if key.startswith('any'):
                    _,a=linear_sum_assignment(m,maximize=key.endswith('max'));np.testing.assert_allclose(direct,m[np.arange(15),a].mean()-diag,atol=1e-12)
            worst=(((np.sort(g,axis=0)+np.sort(c,axis=0))/3-y)/s)**2
            np.testing.assert_allclose(worst.mean(0)@w-diag,r['varying_max'],atol=1e-12)
            assert r['varying_max']>=r['anymax']['delta']>=r['disjointmax']['delta']-1e-12
            r['reduction']=gap;r['retained']={k:100*(1-x/gap) for k,x in [('fixed',r['anymax']['delta']),('disjoint',r['disjointmax']['delta']),('varying',r['varying_max'])]};out[state+h]=r
            print(state,h,r['anymax']['delta'],r['varying_max'],r['retained'])
    write(OUT/'exchange-bound.json',dict(data=out,source=fingerprint(OUT/'cross.json'),plan=fingerprint(Path('docs/exchange-bound.md')),code=fingerprint(Path(__file__))))
