"""Typeset the post-hoc comparisons using the archived full-precision results."""
from pathlib import Path
import json
import numpy as np
import os


def main():
    out=Path(os.environ.get('RUNOFF_OUTPUT',str(Path.cwd()/'results')))
    def read(name):return json.loads((out/(name+'.json')).read_text())
    Z=read('cross');pairs=Z['pairs'];cross=Z['data']['S'];target=read('compare')['data']['S'];checks=read('controls')['report']
    folder=Path('paper/tables');summary=[];detail=[]
    for h in '17':
        a=target[h]['comparisons'];v=cross[h];c=checks['S'+h]['aggregate'];matrix=np.asarray(v['loss_matrix']);assert matrix.shape==(15,15,3)
        iso=np.array([v['rows'][p]['refs']['isolated']['scores'] for p in pairs]);effect=100*(1-matrix[:,:,0]/iso[:,0,None]);assert (effect>0).all()
        diag=matrix[np.arange(15),np.arange(15)];other=(matrix.sum(1)-diag)/14
        np.testing.assert_allclose(diag.mean(0),a['match']['scores']);np.testing.assert_allclose(other.mean(0)-diag.mean(0),-np.array(v['summary']['other']['delta']))
        print(h,effect.min(),effect.max(),(diag<other).sum(0),100*(other-diag).mean(0)[0]/(iso-diag).mean(0)[0]);print('shared',c['shared'])
        summary.append({**{k:r['scores'] for k,r in a.items()},'other':other.mean(0),'shared':c['shared'],'linear':c['linear']['scores'],'self':read('self')['data']['20261028'][h]['shared']['self_scores'],'avg':c['avg']['scores']})
        shared=np.array([target[h]['rows'][p]['isolated']['gain'][0] for p in pairs]);detail.append(np.c_[effect.diagonal(),100*(1-other[:,0]/iso[:,0]),shared,effect[:,0]])
    t=r'''\begin{table*}[t]
    \centering\small
    \caption{Partner exchange on the original 60 basins (exploratory). Each entry averages errors over all 15 issuance pairs with feedback. Fits count stage-2 recipes across pairs, excluding base training. A random mismatch averages losses, whereas averaging readouts combines predictions before scoring. Bold marks the single shared neural fit.}
    \label{tab:transfer}
    \setlength{\tabcolsep}{4pt}
    \begin{tabular}{lcrrrrrr}
    \toprule
    & & \multicolumn{3}{c}{D+1} & \multicolumn{3}{c}{D+7} \\
    Adaptation strategy & Fits & NMSE & MSE & MAE & NMSE & MSE & MAE \\
    \midrule
    '''
    for k,n,r in [('initial','Unadapted','0'),('isolated','Isolated C','1'),('self','Frozen self-copy','1'),('original','Reuse original UK readout','1'),('match','Fit each pair separately','15'),('other','Uniform mismatched readout','15'),('avg','Average all adapted C forecasts','15'),('shared',r'\textbf{Shared neural readout}','1'),('linear','Shared affine calibration','1'),('affine','Per-pair affine calibration','15')]:
        if k in ['match','shared','linear']:t+='\\midrule\n'
        t+=n+' & '+r+' & '+' & '.join(format(x,'.5f' if i%3==0 else '.4f') for i,x in enumerate(np.r_[summary[0][k],summary[1][k]]))+r' \\'+'\n'
    (folder/'transfer.tex').write_text(t+'\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
    t=r'''\begin{table}[t]
    \centering\footnotesize
    \caption{Issued NMSE reductions (\%) from isolated adaptation. Each row uses the same partners at issuance. Fit = that pair; Mix = mean loss of the other 14 fits; All = single shared fit; UK = original fit.}
    \label{tab:pairs}
    \setlength{\tabcolsep}{2.05pt}
    \begin{tabular}{lrrrrrrrr}
    \toprule
     &\multicolumn{4}{c}{D+1}&\multicolumn{4}{c}{D+7}\\
    Pair & Fit & Mix & All & UK & Fit & Mix & All & UK\\
    \midrule
    '''
    for p,line in zip(pairs,np.hstack(detail)):
        t+=p.replace('C','K').replace('F','U')+' & '+' & '.join('%.3f'%x for x in line)+r' \\'+'\n'
        (folder/'pairs.tex').write_text(t+'\\bottomrule\n\\end{tabular}\n\\end{table}\n')


if __name__=='__main__':
    main()
