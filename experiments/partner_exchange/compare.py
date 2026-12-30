from cross import OUT,labels,pairs,bootstrap,sources,KEYS,LOCK,ROOT,Path,np,json,fingerprint,write,loss,per

def report(d,j,state,o,X,S,prior):
    v=d['valid'][:,j];s=d['scale'][v,j];y=d['y'][v,j];b=d['site_index'][v];suffix='' if state=='S' else '_F'
    def old(k):return o[k][v,j]
    iso=3*old('BR_C_isolated_matched_'+state)-old('N_FiLM'+suffix)-old('N_CMAL'+suffix)
    share=S['FCHMTL'][v,j];rows={};totals={};mean=lambda a:np.array([per(b,x).mean() for x in a]);day=d['issue'][v].astype('datetime64[Y]').astype(int)+1970
    for i,pair in enumerate(pairs):
        h1,h2=[old(labels[k]+suffix) for k in pair];bg=h1+h2;init=old('N_C'+suffix)
        co=np.array(json.loads((OUT/f'fit-{pair}.json').read_text())['affine'])[j]
        z={'affine':np.c_[init,h1,h2,s]@co,'shared':(share+bg)/3,'match':(X[pair][v,j]+bg)/3,'isolated':(iso+bg)/3,'initial':(init+bg)/3,'original':(X['FC'][v,j]+bg)/3}
        for key in ['FCH','MTL']:
            if not set(pair)&set(key):z['heldout']=(S[key][v,j]+bg)/3
        terms={k:loss(a.clip(min=0),y,s) for k,a in z.items()};a=mean(terms['shared']);row={}
        for k,e in terms.items():
            score=mean(e);row[k]=dict(scores=score,gain=100*(1-a/score),wins=[int((per(b,diff)<-1e-12).sum()) for diff in terms['shared']-e])
            if k in ('affine','isolated','initial','original'):np.testing.assert_allclose(score,prior['rows'][pair]['refs'][k]['scores'],rtol=1e-11)
            if k=='match':np.testing.assert_allclose(score,prior['rows'][pair]['scores'],rtol=1e-11)
            if k!='heldout':totals.setdefault(k,np.zeros_like(e));totals[k]+=e/len(pairs)
        rows[pair]=row
    summary={};bs={}
    for k,ref in totals.items():
        if k=='shared':continue
        a=totals['shared'];diff=a-ref;cost=mean(ref);ratio=100*(1-mean(a)/cost);st=np.stack([per(b,t) for t in diff]);r=np.stack([per(b,t) for t in ref])
        pct=np.array([row[k]['gain'] for row in rows.values()]);annual=[]
        for year in range(2009,2015):
            u=day==year;idx=np.unique(b[u],return_inverse=True)[1];annual.append([-100*per(idx,t[u]).mean()/per(idx,e[u]).mean() for t,e in zip(diff,ref)])
        huc=[-100*st[:,d['huc']!=h].mean(1)/r[:,d['huc']!=h].mean(1) for h in sorted(set(d['huc']))]
        summary[k]=dict(scores=cost,gain=ratio,win_pairs=(pct>0).sum(0),win_basins=(st<0).sum(1),mean_diff=st.mean(1),pair_range=np.stack([pct.min(0),np.median(pct,0),pct.max(0)]),annual=annual,huc_loo=huc,basin_loo_min=np.min(-100*(st.sum(1)[:,None]-st)/(r.sum(1)[:,None]-r),1))
        if k in ('isolated','match','affine','initial'):
            for l in [0,2]:bs[k+str(l)]=diff[l]
        print(state,(1,7)[j],k,ratio.round(3),(pct>0).sum(0),'range',pct[:,0].min().round(3),pct[:,0].max().round(3))
    held={p:100*(1-t['heldout']['scores']/t['isolated']['scores']) for p,t in rows.items() if 'heldout' in t};print('held',np.round(list(held.values()),3))
    return dict(rows=rows,comparisons=summary,held_vs_isolated=held,intervals=bootstrap(d,v,j,b,bs) if state=='S' else {})

if __name__=='__main__':
    d,_,_=sources();cross=json.loads((OUT/'cross.json').read_text());data={};banks=[];inputs={}
    for key in ['outputs','shared']:
        f=OUT/(key+'.npz');inputs[key]=fingerprint(f);assert inputs[key]==json.loads(f.with_suffix('.json').read_text())['digest']
        with np.load(f) as z:
            for k in KEYS:np.testing.assert_array_equal(z[k],d[k])
            banks.append(dict(z))
    with np.load(ROOT/json.loads(LOCK.read_text())['inputs']['original_predictions']['file']) as z:
        o={k:z[k] for k in z if k.startswith(('N_','TiDE_S','LSTM_S','BR_C_isolated_matched'))}
    for state in ('S','F'):data[state]={h:report(d,j,state,o,*banks,cross['data'][state][str(h)]) for j,h in enumerate([1,7])}
    write(OUT/'compare.json',dict(data=data,inputs=inputs,code=fingerprint(Path(__file__))))
