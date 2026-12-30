"""Read only issued replay data; no fitting or interpolation of outcomes."""
from pathlib import Path
import numpy as np
import json, hashlib

KEYS=['issue','site_index','target_date']

def fingerprint(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def write(path,obj):
    text=json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False,default=lambda v:v.tolist())
    with Path(path).open('x') as f: f.write(text+'\n')

def archive60(root,lock_path):
    ROOT=Path(root).resolve();lock=json.loads(Path(lock_path).read_text())['inputs']
    prefix='retained-background-full-reproduction-2026-11-17/'
    source={k:ROOT/lock[k]['file'] for k in ['grid','original_predictions','affine_predictions','cohort']}
    files={lock[k]['file']:fingerprint(p) for k,p in source.items()}
    for k,p in source.items(): assert files[lock[k]['file']]==lock[k]['sha256']
    sites=json.loads(source.pop('cohort').read_text())['sites']
    assert len(set(sites))==len(sites)==60
    with np.load(source.pop('grid')) as grid: d=dict(grid)
    d['site_index']=d['site_index'].astype(int)
    np.testing.assert_array_equal(np.unique(d['site_index']),np.arange(60))
    np.testing.assert_array_equal(d['issue']-1,d['forecast_origin'])
    np.testing.assert_array_equal(d['target_date'],d['issue'][:,None]+[1,7])
    np.testing.assert_array_equal(d['maturity'],d['target_date']+2)
    ok=d['input_available']&d['observation_valid']&(d['target_date']<np.datetime64('2015-01-01'))
    assert ok.sum(0).tolist()==[126221,125861]
    assert np.isfinite(d['y'][ok]).all() and (d['scale']>0).all()
    d.update(valid=ok,sites=sites,files=files)
    for k,path in source.items():
        with np.load(path) as p:
            for col in KEYS: np.testing.assert_array_equal(d[col],p[col])
            if 'valid' in p: np.testing.assert_array_equal(ok,p['valid'])
            if k=='original_predictions':
                for state,tag in [('F','_F'),('S','')]:
                    x=np.stack([p['N_'+name+tag] for name in ('C','FiLM','CMAL')],-1)
                    np.testing.assert_allclose(x.mean(-1),p['C_FiLM_CMAL'+tag],rtol=1e-12,atol=1e-12)
                    d['pool'+state]=x
                for key in ('B','selected_strong_ordinary','N_Z','N_R','LSTM_S','TiDE_S'): d[key]=p[key]
                np.testing.assert_allclose(d['B'][ok],d['base'][ok])
            if k=='affine_predictions':
                for state in 'FS': d['aff'+state]=p['affine_'+state]
            if k=='original_predictions':
                for state in 'FS':
                    d['main'+state]=p['BR_C_full_'+state]
    for st in 'FS':
        x=d['pool'+st][ok]; z=d['main'+st][ok]
        assert np.isfinite(x).all() and np.isfinite(z).all() and x.min()>=0
        assert np.min(z*3-x[:,1:].sum(1))>=-1e-8
    return d

def macro(b,x):
    c=np.bincount(b);return (np.bincount(b,weights=x)[c>0]/c[c>0]).mean()

def scores(b,y,s,p):
    e=p-y
    return np.array([macro(b,v) for v in ((e/s)**2,e**2,abs(e))])
