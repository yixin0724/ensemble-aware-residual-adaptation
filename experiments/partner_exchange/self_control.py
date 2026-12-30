"""Hold the original C fixed as both partners: tripled initial residual, no external prediction."""
from refit import (runtime,preparation,doc,Guard,checked,rt,C,basin_lead_weights,OUT,pairs,files,torch)
from cross import sources,ROOT,LOCK,json,np,labels,KEYS,loss,bootstrap,Path,write,fingerprint
from archive import macro

seeds=(20261028,20261029,20261030)
def fit():
    r=runtime('refit');batch=r.prepare('refit',C);d=batch.dataset;ref,c,src=preparation(d)
    rule=doc('programme/background/selection/report.json')['groups']['C_full']['condition_spec'];g=Guard();models={}
    w=basin_lead_weights(d['site_index'],np.ones_like(c,bool))
    for seed in seeds:
        torch.manual_seed(seeds[0]);ms=[r.load_frozen(checked(v['model']),C,expected_sha256=v['model']['sha256']) for v in ref['origins'][C]]
        net=rt.ConfirmationTrainer(ms,batch,rule,maximum_extra_epochs=1);net.rng=np.random.default_rng(seed)
        st=net.train_epoch(batch,np.stack([c,c]),w,g);assert st['batches']==1522;models[str(seed)]=net.models;print(seed,g.check())
    return models

if __name__=='__main__':
    torch.set_num_threads(2);models=fit();r=runtime('development');p=r.prepare('development',C);g=Guard();d,_,_=sources()
    for k in KEYS:np.testing.assert_array_equal(p.dataset[k],d[k])
    preds={k:rt.mean_three(np.stack([rt.decoded_grid(m,p,g) for m in ms])) for k,ms in models.items()}
    target=OUT/'self.npz'
    with target.open('xb') as f:np.savez_compressed(f,**preds,**{k:d[k] for k in KEYS})
    with np.load(ROOT/json.loads(LOCK.read_text())['inputs']['original_predictions']['file']) as z:
        old={k:z[a] for k,a in labels.items()}
    with np.load(OUT/'outputs.npz') as f,np.load(OUT/'shared.npz') as a,np.load(OUT/'order.npz') as z:
        others=dict(z);others['20261028original']=f['FC'];others['20261028shared']=a['FCHMTL']
    out={}
    for seed,v in preds.items():
        out[seed]={}
        for j,h in enumerate('17'):
            mask=d['valid'][:,j];s=d['scale'][mask,j];b=d['site_index'][mask];y=d['y'][mask,j];res={};ds={}
            for name,ps in [('original',['FC']),('shared',pairs)]:
                mean=lambda mat: np.array([macro(b,x) for x in mat]);x=others[seed+name][mask,j];mats=[]
                for pair in ps:
                    bg=old[pair[0]][mask,j]+old[pair[1]][mask,j]
                    mats.append([loss((bg+u)/3,y,s) for u in [v[mask,j],x]])
                a,t=np.mean(mats,0);scores=mean(a);res[name]=dict(self_scores=scores,method=mean(t),reduction=100*(1-mean(t)/scores));ds[name]=(t-a)[0];print(seed,h,name,res[name]['reduction'])
            if seed=='20261028':res['ci']=bootstrap(d,mask,j,b,ds);print(res['ci'])
            out[seed][h]=res
    write(OUT/'self.json',dict(data=out,inputs=files,source=fingerprint(target),code=fingerprint(Path(__file__)),protocol=fingerprint(Path('docs/self.md'))))
