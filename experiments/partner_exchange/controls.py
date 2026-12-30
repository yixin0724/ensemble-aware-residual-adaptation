"""Verify the isolated readout directly and compare two single-fit alternatives."""
from refit import (runtime, preparation, doc, rt, C, checked, files, Guard, pairs, np, json, OUT,
                   write, Path, fingerprint, torch)
from cross import sources, KEYS, ROOT, LOCK, labels, bootstrap
from archive import scores


def fit():
    d=runtime('refit').bundle.paired('refit');ref,c,src=preparation(d)
    b=d['site_index'];w=1/(np.bincount(b)[b]*60*len(pairs));pen=np.diag([1.,2.,1.]);beta=[]
    for j in [0,1]:
        s=d['scale'][:,j];y=d['y'][:,j]/s
        a=pen.copy();t=a@np.array([1/3,1/3,0])
        for p in pairs:
            g=src[p[0]][:,j]+src[p[1]][:,j];x=np.c_[c[:,j]/s,g/s,np.ones(len(s))]
            a+=x.T@(w[:,None]*x);t+=x.T@(w*y)
        beta.append(np.linalg.solve(a,t))
    return np.array(beta)


def baseline():
    r=runtime('development');batch=r.prepare('development',C);guard=Guard();out={}
    for name,ms in [('isolated',doc('programme/background/refits/C_isolated_matched/report.json')['models']),('initial',doc('programme/background/prepared/refit.json')['origins'][C])]:
        models=[r.load_frozen(checked(v['model']),C,expected_sha256=v['model']['sha256']) for v in ms]
        out[name]=rt.mean_three(np.stack([rt.decoded_grid(m,batch,guard) for m in models]))
    return out,batch.dataset


def main():
    torch.set_num_threads(2);beta=fit();print('coefficients',beta);base,grid=baseline();d,_,_=sources()
    with np.load(ROOT/json.loads(LOCK.read_text())['inputs']['original_predictions']['file']) as z:
        for k in KEYS:
            for f in [z,grid]:np.testing.assert_array_equal(f[k],d[k])
        old={k:z[k] for k in z if k.startswith(('N_','TiDE_S','LSTM_S','BR_C_isolated_matched'))}
    bank=[]
    for name in ['shared','outputs']:
        f=OUT/(name+'.npz');assert fingerprint(f)==json.loads(f.with_suffix('.json').read_text())['digest']
        with np.load(f) as a:bank.append(dict(a))
    sh,pr=bank;report={};prior=json.loads((OUT/'compare.json').read_text())['data']
    for state,suf in [('S',''),('F','_F')]:
        for j,h in enumerate(['1','7']):
            m=d['valid'][:,j];b=d['site_index'][m];s=d['scale'][m,j];y=d['y'][m,j];o=lambda k:old[k+suf][m,j]
            iso=base['isolated'][m,j];init=base['initial'][m,j];shared=sh['FCHMTL'][m,j];avg=np.mean([pr[p][m,j] for p in pairs],0)
            np.testing.assert_allclose(iso,3*old['BR_C_isolated_matched_'+state][m,j]-o('N_FiLM')-o('N_CMAL'),rtol=0,atol=1e-12)
            np.testing.assert_array_equal(init,o('N_C'));acc={};res={};diff={}
            for p in pairs:
                g=o(labels[p[0]])+o(labels[p[1]]);shares=(shared+g)/3
                forecasts=dict(isolated=(iso+g)/3,shared=shares,avg=(avg+g)/3,linear=np.maximum(0,np.c_[init,g,s]@beta[j]))
                acc[p]={k:scores(b,y,s,u) for k,u in forecasts.items()}
                for k in ('isolated','shared'):np.testing.assert_allclose(acc[p][k],prior[state][h]['rows'][p][k]['scores'],rtol=1e-11)
                diff.setdefault('nmse',np.zeros_like(y));diff.setdefault('mae',np.zeros_like(y));diff['nmse']+=((shares-y)**2-(forecasts['linear']-y)**2)/s**2/15;diff['mae']+=(np.abs(shares-y)-np.abs(forecasts['linear']-y))/15
            a=np.stack([acc[p]['shared'] for p in pairs]);res['shared']=a.mean(0)
            for k in ('isolated','linear','avg'):
                r=np.stack([acc[p][k] for p in pairs]);res[k]=dict(scores=r.mean(0),pct=100*(1-a.mean(0)/r.mean(0)),wins=(a<r).sum(0));print(state,h,k,res[k])
            if state=='S':res['ci']=bootstrap(d,m,j,b,diff);print(res['ci'])
            report[state+h]=dict(aggregate=res,rows=acc)
    write(OUT/'controls.json',dict(beta=beta,report=report,inputs=files,code=fingerprint(Path(__file__))))

if __name__=='__main__':main()
