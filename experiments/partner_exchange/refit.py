"""Exhaustive fixed-background intervention; never write to the original replay."""
import json, time, resource, shutil, itertools, sys, gc
from pathlib import Path
import numpy as np
import torch
import os
from archive import ROOT,KEYS,fingerprint,write,bind
from runoff_response.prepared_input_bundle import PreparedInputBundle
from runoff_response.prepared_residual_runtime import PreparedResidualRuntime
from runoff_response.fixed_background_continuation import basin_lead_weights,mean_three
import background_risk_confirmation_runtime_v1 as rt

R=Path(os.environ.get('RUNOFF_RUN_ROOT', ROOT)).resolve();OUT=Path(os.environ.get('RUNOFF_OUTPUT', str(ROOT/'results'))).resolve();PLAN=Path(__file__).with_name('protocol.md')
C='conditional_C';names=dict(F='entity_film_huber',C='ref_cmal',H='unit_huber',M='ref_mse',T='tide',L='forecast_lstm')
pairs=[''.join(p) for p in itertools.combinations(names,2)]
files={}

def checked_bind(path):
    f=bind(path);files[path]=fingerprint(f);return f

def doc(path):return json.loads(bind(path).read_text())

def checked(item):
    p=checked_bind(item['path']);assert files[item['path']]==item['sha256'];return p

class Guard:
    def __init__(self):self.start=time.monotonic()
    def check(self):
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30
        if peak>4.5 or time.monotonic()-self.start>3600 or shutil.disk_usage('.').free<5*2**30:raise RuntimeError('local budget')
        return dict(peak_gib=peak,elapsed=time.monotonic()-self.start)


def runtime(phase):
    spec=doc(f"inputs/{'early' if phase=='refit' else 'later'}-bundle.json")
    assert len(spec['sites'])==60
    config=doc('programme/configuration/mixed.json')
    return PreparedResidualRuntime(PreparedInputBundle(R,spec),{C:config['families'][C]['definition']})


def preparation(d):
    ref=doc('programme/background/prepared/refit.json');seal=doc('programme/neural/joint-freeze.json');assert seal['all_declared_members_refit']
    with np.load(checked(ref['phases']['refit'])) as z:
        for k in KEYS:np.testing.assert_array_equal(d[k],z[k])
        assert z['valid'].all();base=mean_three(z[C]);orig=z['background']
    assert len(base)==194700 and d['target_date'].max()+np.timedelta64(2,'D')<=np.datetime64('2009-01-02')
    bank={}
    for letter,fam in names.items():
        rows=[]
        for seed in (20261028,20261029,20261030):
            v=seal['refits'][f'{fam}_s{seed}_S'];assert v['rows']==len(base) and v['phase']=='refit' and v['latest_fit_maturity']=='2009-01-02'
            assert v['completed_epochs']==seal['selections'][fam]['model_choice']['epoch']
            with np.load(checked(v['checkpoints'][str(v['completed_epochs'])]['prediction'])) as a:rows.append(a['prediction'])
        bank[letter]=mean_three(np.stack(rows));assert bank[letter].shape==base.shape and np.isfinite(bank[letter]).all()
    np.testing.assert_array_equal(orig,np.stack([bank['F'],bank['C']]))
    return ref,base,bank


def ridge(d,x):
    b=d['site_index'];w=np.sqrt(1/(60*np.bincount(b)[b]));p=np.r_[np.ones(3)/3,0.];co=[]
    for j in (0,1):
        s=d['scale'][:,j];X=np.c_[x[:,j]/s[:,None],np.ones(len(b))]*w[:,None];y=w*d['y'][:,j]/s
        beta=np.linalg.solve(X.T@X+np.eye(4),X.T@y+p)
        np.testing.assert_allclose(beta,np.linalg.lstsq(np.vstack([X,np.eye(4)]),np.r_[y,p],rcond=None)[0],atol=1.e-11);co.append(beta)
    return np.array(co)


def train():
    guard=Guard();rtm=runtime('refit');batch=rtm.prepare('refit',C);d=batch.dataset
    ref,base,bank=preparation(d);rule=doc('programme/background/selection/report.json')['groups']['C_full']['condition_spec']
    old=doc('programme/background/refits/C_full/report.json')['models'];w=basin_lead_weights(d['site_index'],np.ones_like(base,bool))
    for pair in pairs:
        target=OUT/f'fit-{pair}.pt';info=target.with_suffix('.json')
        if info.exists():
            rec=json.loads(info.read_text());assert rec['digest']==fingerprint(target) and rec['protocol']==fingerprint(PLAN) and rec['code']==fingerprint(Path(__file__));continue
        t=time.monotonic();torch.manual_seed(20261028)
        models=[rtm.load_frozen(checked(v['model']),C,expected_sha256=v['model']['sha256']) for v in ref['origins'][C]]
        trainer=rt.ConfirmationTrainer(models,batch,rule,maximum_extra_epochs=1)
        assert [sum(x.numel() for x in params) for params in trainer.trainable]==[396]*3
        bg=np.stack([bank[k] for k in pair]);stats=trainer.train_epoch(batch,bg,w,guard);states=[]
        for i,model in enumerate(trainer.models):
            if pair=='FC':
                expected=torch.load(checked(old[i]['model']),weights_only=True,map_location='cpu')['state']
                assert all(torch.equal(expected[k],v) for k,v in model.state_dict().items())
            states.append(model.state_dict())
        co=ridge(d,np.stack([base,*bg],2))
        with target.open('xb') as fp:torch.save(states,fp)
        write(info,dict(pair=pair,stats=stats,affine=co,protocol=fingerprint(PLAN),code=fingerprint(Path(__file__)),inputs=files,digest=fingerprint(target),seconds=time.monotonic()-t,resources=guard.check()))
        print(pair,stats['batches'],guard.check());del trainer,states,models

if __name__=='__main__':
    if not (R/'programme/background/prepared/refit.json').is_file():
        raise SystemExit('Set RUNOFF_RUN_ROOT to a completed 245-stage run root.')
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);train()
