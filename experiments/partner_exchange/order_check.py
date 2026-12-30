"""Repeat only stage 2 under two extra common permutations, with all else held fixed."""
from refit import (Guard, runtime, preparation, C, rt, checked, doc, np, Path, time, torch,
                   basin_lead_weights,OUT,fingerprint,KEYS,files,write,pairs)
from gate import sources,loss,per
import os
from archive import LOCK,ROOT,json
from cross import labels


def fitted():
    guard=Guard();r=runtime('refit');p=r.prepare('refit',C);d=p.dataset;ref,_,src=preparation(d)
    rules=doc('programme/background/selection/report.json')['groups'];w=basin_lead_weights(d['site_index'],np.ones_like(d['y'],bool))
    bg=np.stack([src['F'],src['C']]);avg=np.mean(list(src.values()),axis=0);mix=np.stack([avg,avg]);trained={}
    for seed in (20261029,20261030):
        trained[seed]={}
        for label in ('isolated','original','shared'):
            torch.manual_seed(20261028);models=[r.load_frozen(checked(v['model']),C,expected_sha256=v['model']['sha256']) for v in ref['origins'][C]]
            rule=rules['C_isolated_matched' if label=='isolated' else 'C_full']['condition_spec']
            net=rt.ConfirmationTrainer(models,p,rule,maximum_extra_epochs=1);net.rng=np.random.default_rng(seed)
            net.train_epoch(p,mix if label=='shared' else bg,w,guard);trained[seed][label]=net.models
            print(seed,label,guard.check())
    return trained

if __name__=='__main__':
    torch.set_num_threads(2);models=fitted();guard=Guard();r=runtime('development');p=r.prepare('development',C)
    pred={str(seed)+k:rt.mean_three(np.stack([rt.decoded_grid(m,p,guard) for m in v])) for seed,bank in models.items() for k,v in bank.items()}
    d,_,_=sources();results={}
    for k in KEYS:np.testing.assert_array_equal(d[k],p.dataset[k])
    with np.load(ROOT/json.loads(LOCK.read_text())['inputs']['original_predictions']['file']) as z:family={k:z[tag] for k,tag in labels.items()}
    for seed in models:
        results[seed]={}
        for j,h in enumerate((1,7)):
            v=d['valid'][:,j];b=d['site_index'][v];s=d['scale'][v,j];y=d['y'][v,j];report={};pooled=[]
            for pair in pairs:
                bg=family[pair[0]][v,j]+family[pair[1]][v,j]
                def evaluate(label):return np.array([per(b,e).mean() for e in loss((bg+pred[str(seed)+label][v,j])/3,y,s)])
                shared,orig,iso=map(evaluate,('shared','original','isolated'));pooled.append([shared,iso]);report[pair]=dict(shared=100*(1-shared/iso),original=100*(1-orig/iso))
            a,i=np.mean(pooled,0);results[seed][h]=dict(aggregate=100*(1-a/i),pairs=report);print(h,report['FC']['original'],100*(1-a/i),min(r['shared'][0] for r in report.values()))
    target=OUT/'order.npz'
    with target.open('xb') as f:np.savez_compressed(f,**pred,**{k:d[k] for k in KEYS})
    write(target.with_suffix('.json'),dict(data=results,digest=fingerprint(target),sources=files,code=fingerprint(Path(__file__))))
