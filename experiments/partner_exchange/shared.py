from refit import (Guard, runtime, preparation, C, rt, checked, doc, np, Path, time, names, pairs, torch,
                   basin_lead_weights,OUT,fingerprint,KEYS,files,write)


def train():
    guard=Guard();r=runtime('refit');p=r.prepare('refit',C);d=p.dataset;ref,c,src=preparation(d)
    rule=doc('programme/background/selection/report.json')['groups']['C_full']['condition_spec']
    w=basin_lead_weights(d['site_index'],np.ones_like(c,bool));models={};log={}
    for key in ['FCHMTL','FCH','MTL']:
        torch.manual_seed(20261028)
        m=[r.load_frozen(checked(v['model']),C,expected_sha256=v['model']['sha256']) for v in ref['origins'][C]]
        net=rt.ConfirmationTrainer(m,p,rule,maximum_extra_epochs=1)
        mean=np.mean([src[k] for k in key],axis=0);q=np.stack([mean,mean]);sums=np.stack([src[a]+src[b] for a,b in pairs if a in key and b in key])
        np.testing.assert_allclose(sums.mean(0),2*mean,rtol=1e-12,atol=1e-12)
        for yhat in [c,np.zeros_like(c)]:
            full=np.mean((((yhat+sums)/3-d['y'])/d['scale'])**2,axis=0)
            reduced=(((yhat+2*mean)/3-d['y'])/d['scale'])**2+np.var(sums,axis=0)/(9*d['scale']**2)
            np.testing.assert_allclose(full,reduced,atol=1e-11,rtol=1e-10)
        t=time.monotonic();meta=net.train_epoch(p,q,w,guard);elapsed=time.monotonic()-t
        f=OUT/f'shared-{key}.pt';models[key]=net.models
        with f.open('xb') as fp:torch.save([a.state_dict() for a in net.models],fp)
        log[key]=dict(stats=meta,seconds=elapsed,digest=fingerprint(f));print(key,elapsed,guard.check())
    return models,log

if __name__=='__main__':
    torch.set_num_threads(2);models,info=train();guard=Guard();r=runtime('development');rt.validate_prediction_phase(r,'development','2009-01-02');p=r.prepare('development',C)
    pred={k:rt.mean_three(np.stack([rt.decoded_grid(m,p,guard) for m in v])) for k,v in models.items()}
    f=OUT/'shared.npz'
    with f.open('xb') as fp:np.savez_compressed(fp,**pred,**{k:p.dataset[k] for k in KEYS})
    write(f.with_suffix('.json'),dict(log=info,digest=fingerprint(f),inputs=files,code=fingerprint(Path(__file__)),protocol=fingerprint(Path('docs/shared.md'))))
