"""Decode every checkpoint with the same feature rows, without evaluation labels."""
from refit import OUT,PLAN,KEYS,C,torch,rt,runtime,Guard,json,write,fingerprint,np,doc,checked,files,Path,pairs

if __name__=='__main__':
    torch.set_num_threads(2);guard=Guard();rtm=runtime('development');rt.validate_prediction_phase(rtm,'development','2009-01-02')
    batch=rtm.prepare('development',C);d=batch.dataset
    ref=doc('programme/background/prepared/refit.json');src=doc('programme/background/evaluation/report.json')['prediction']
    models=[rtm.load_frozen(checked(v['model']),C,expected_sha256=v['model']['sha256']) for v in ref['origins'][C]]
    bank={};digests={}
    for p in pairs:
        target=OUT/f'fit-{p}.pt';meta=json.loads(target.with_suffix('.json').read_text());digests[p]=fingerprint(target)
        assert digests[p]==meta['digest'] and meta['protocol']==fingerprint(PLAN) and meta['code']==fingerprint(Path('refit.py'))
        states=torch.load(target,map_location='cpu',weights_only=True)
        for m,w in zip(models,states,strict=True):m.load_state_dict(w,strict=True)
        z=np.stack([rt.decoded_grid(m,batch,guard) for m in models]);bank[p]=rt.mean_three(z)
        if p=='FC':
            with np.load(checked(src)) as a:
                for k in KEYS:np.testing.assert_array_equal(a[k],d[k])
                for tag,key in [('','S'),('_F','F')]:
                    base=np.stack([a['N_FiLM'+tag],a['N_CMAL'+tag]]);issued=d['input_available']
                    np.testing.assert_array_equal(rt.complete_point(z,base)[issued],a['BR_C_full_'+key][issued])
        print(p,guard.check())
    f=OUT/'outputs.npz'
    with f.open('xb') as fp:np.savez_compressed(fp,**bank,**{k:d[k] for k in KEYS})
    write(f.with_suffix('.json'),dict(models=digests,source=files,code=fingerprint(Path(__file__)),digest=fingerprint(f)))
