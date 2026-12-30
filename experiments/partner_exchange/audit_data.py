"""Recompute the original 58-system scores and create a forecast-free numerical appendix."""
from pathlib import Path
from cross import pairs, labels, sources, LOCK, ROOT, fingerprint, np, json, OUT
from archive import scores
import re

def matrix(h,field):return json.loads((OUT/field).read_text())['data']['S'][h]
def report(d,j,arch,acc):
    h=str((1,7)[j]);m=d['valid'][:,j];s=d['scale'][m,j];b=d['site_index'][m];y=d['y'][m,j];w=1/(60*np.bincount(b)[b]);assert abs(w.sum()-1)<1e-12
    for k in arch.files[:-3]:
        key=k.replace('_',r'\_').replace('|',r'\textbar{}');line=next(v for v in acc if ('{'+key+'}') in v)
        col=[float(x) for x in re.findall(r'\d+\.\d+',line)][j*3:j*3+3];np.testing.assert_allclose(scores(b,y,s,arch[k][m,j]),col,rtol=0,atol=5.00001e-5)
    print(h,'verified',len(arch.files)-3,'original models')
    x=matrix(h,'cross.json');t=matrix(h,'compare.json');g=np.array([arch[labels[i]][m,j]+arch[labels[k]][m,j] for i,k in pairs]);assert np.isfinite(g).all()
    with np.load(OUT/'outputs.npz') as q:c=np.array([q[p][m,j] for p in pairs])
    cost=((g-g.mean(0))/s*w)@((c-c.mean(0))/s).T*(2/9)
    # Fresh matrix via weighted squared distances, without the original error loop.
    u=(g-3*y)/(3*s);v=c/(3*s);r=((u*u)@w)[:,None]+((v*v)@w)[None,:]+2*(u*w)@v.T
    np.testing.assert_allclose(r,np.array(x['loss_matrix'])[:,:,0],rtol=1e-12)
    c0=arch['BR_C_isolated_matched_S'][m,j]*3-g[0];baseline=(((g+c0-3*y)/(3*s))**2)@w
    more={}
    for k,tag in [('shared','FCHMTL'),('self','20261028')]:
        with np.load(OUT/(k+'.npz')) as z:more[k]=(((g+z[tag][m,j]-3*y)/(3*s))**2)@w
    np.testing.assert_allclose(more['shared'],[t['rows'][p]['shared']['scores'][0] for p in pairs],rtol=1e-12)
    np.testing.assert_allclose(more['self'].mean(),json.loads((OUT/'self.json').read_text())['data']['20261028'][h]['shared']['self_scores'][0],rtol=1e-12)
    return dict(lead=h,isolated=baseline,**more,loss=r,interaction=cost)

if __name__=='__main__':
    old=Path(os.environ['RUNOFF_MANUSCRIPT_ROOT']);stored=json.loads((OUT/'old-sources.json').read_text());assert all(fingerprint(old/k)==v for k,v in stored.items());print(len(stored),'original sources unchanged')
    d,_,_=sources();acc=Path('paper/tables/supplement-systems.tex').read_text().splitlines()
    with np.load(ROOT/json.loads(LOCK.read_text())['inputs']['original_predictions']['file']) as z:
        assert len(z.files)==61;record=[report(d,j,z,acc) for j in (0,1)]
    path=Path('audit');path.mkdir(exist_ok=True)
    (path/'summary.json').write_text(json.dumps(dict(order=[p.replace('F','U').replace('C','K') for p in pairs],issued=record),allow_nan=False,indent=2,default=lambda a:a.tolist())+'\n')
