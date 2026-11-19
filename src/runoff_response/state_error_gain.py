"""A signed, bounded error-gain residual layer and ordinary matched controls."""
import itertools
import numpy as np
import torch
from torch import nn
from .error_memory import feature_names, LEADS, MEMBERS, HALF_LIVES

KINDS=('free_context','free_memory','constant_gain_bias','dynamic_gain','dynamic_gain_bias','same_gain_bias')
STRENGTHS=(0.,.1,.25,.5,.75,1.)
RIDGES=(0.,.001,.01,.1,1.,10.,100.)


def configurations():
    return [dict(kind=k,learning_rate=lr,weight_decay=wd,epochs=96,batch_size=512,hidden=64,
                 name=f'{k}_lr{lr:g}_wd{wd:g}')
            for k,lr,wd in itertools.product(KINDS,(.001,.0003),(.0001,.01))]


def pooled_errors(memory,weights,target,same_only=False):
    """Recombine already matured errors using the current fitted expert weights."""
    if target not in (0,1) or weights.shape!=(len(memory),4):
        raise ValueError('Invalid target or four-expert prior')
    np.testing.assert_allclose(weights.sum(axis=1),1.,atol=1e-6,rtol=0)
    if np.any(weights<0): raise ValueError('Negative prior')
    names=feature_names(); columns=[]
    for j in (target,) if same_only else (target,1-target):
        for stat in ('latest',*[f'mean_t{t}' for t in HALF_LIVES]):
            columns.append([names.index(f'{stat}_h{LEADS[j]}_{m}') for m in MEMBERS])
    values=np.einsum('nrm,nm->nr',memory[:,columns],weights)
    if not np.isfinite(values).all(): raise FloatingPointError('Nonfinite pooled error')
    return values.astype(np.float32)


def bounded_gain(raw):
    return raw/(1+torch.sum(torch.abs(raw),dim=-1,keepdim=True))


class StateErrorGain(nn.Module):
    def __init__(self,width,kind,hidden=64):
        super().__init__()
        if kind not in KINDS: raise ValueError(kind)
        self.kind=kind; self.rules=4 if kind=='same_gain_bias' else 8
        self.trunk=nn.Sequential(nn.Linear(width,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU())
        nout=1 if kind.startswith('free') or kind=='constant_gain_bias' else self.rules+(kind!='dynamic_gain')
        self.head=nn.Linear(hidden,nout)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        if kind=='constant_gain_bias': self.raw_gain=nn.Parameter(torch.zeros(self.rules))

    def forward(self,x,error,return_parts=False):
        if error.shape[1]!=self.rules: raise ValueError('Incorrect error basis')
        raw=self.head(self.trunk(x))
        if self.kind.startswith('free'):
            bias=raw[:,0]; gain=torch.zeros_like(error)
        elif self.kind=='constant_gain_bias':
            bias=raw[:,0]; gain=bounded_gain(self.raw_gain[None]).expand(len(x),-1)
        elif self.kind=='dynamic_gain':
            bias=torch.zeros_like(raw[:,0]); gain=bounded_gain(raw)
        else:
            bias=raw[:,0]; gain=bounded_gain(raw[:,1:])
        carried=-(gain*error).sum(dim=1); delta=bias+carried
        return (delta,bias,carried,gain) if return_parts else delta


def physical_prediction(anchor,scale,delta,strength):
    if strength not in STRENGTHS: raise ValueError('Undeclared output strength')
    if strength==0: return np.asarray(anchor).copy()
    return np.maximum(np.asarray(anchor)+strength*np.asarray(scale)*delta,0.)


def expanded_features(context,error,kind):
    if kind not in ('linear','interactions'): raise ValueError(kind)
    parts=[context,error]
    if kind=='interactions': parts.append((context[:,:,None]*error[:,None,:]).reshape(len(context),-1))
    return np.column_stack(parts).astype(float,copy=False)


def fit_weighted_ridge(context,error,target,weight,kind,guard=None,block=1024):
    """Sufficient statistics of a weighted standardized design; no label outside inputs."""
    n=len(target)
    if len(context)!=n or len(error)!=n or len(weight)!=n or np.any(weight<=0):
        raise ValueError('Invalid weighted fit')
    total=float(np.sum(weight)); dim=context.shape[1]+error.shape[1]
    if kind=='interactions': dim+=context.shape[1]*error.shape[1]
    elif kind!='linear': raise ValueError(kind)
    first=np.zeros(dim); second=np.zeros((dim,dim)); cross=np.zeros(dim)
    ymean=float(np.dot(weight,target)/total)
    for start in range(0,n,block):
        sl=slice(start,start+block); x=expanded_features(context[sl],error[sl],kind); w=weight[sl]
        first+=x.T@w
        second+=x.T@(x*w[:,None])
        cross+=x.T@(w*target[sl])
        if guard: guard.check()
    mean=first/total; covariance=second/total-np.outer(mean,mean)
    covariance=(covariance+covariance.T)/2
    std=np.sqrt(np.maximum(np.diag(covariance),0.)); std[std<1e-6]=1.
    gram=covariance/std[:,None]/std[None,:]
    rhs=(cross/total-mean*ymean)/std
    eigen,vec=np.linalg.eigh((gram+gram.T)/2)
    tolerance=max(float(np.max(np.abs(eigen))),1.)*1e-10
    if eigen.min() < -tolerance: raise FloatingPointError('Materially indefinite normal matrix')
    eigen=np.maximum(eigen,0.); transformed=vec.T@rhs
    if guard: guard.check()
    return dict(mean=mean,std=std,target_mean=np.array(ymean),eigen=eigen,eigenvectors=vec,
                rhs_in_basis=transformed,eigen_cutoff=np.array(tolerance),fitted_rows=np.array(n))


def ridge_coefficients(fit,ridge):
    if ridge<0: raise ValueError('Negative ridge')
    eigen=fit['eigen']; transformed=fit['rhs_in_basis']
    if ridge==0:
        ratios=np.divide(transformed,eigen,out=np.zeros_like(transformed),where=eigen>fit['eigen_cutoff'])
    else: ratios=transformed/(eigen+ridge)
    return fit['eigenvectors']@ratios


def ridge_predict(context,error,fit,ridge,kind,guard=None,block=2048):
    coefficient=ridge_coefficients(fit,ridge); values=[]
    for start in range(0,len(context),block):
        sl=slice(start,start+block); x=expanded_features(context[sl],error[sl],kind)
        values.append(((x-fit['mean'])/fit['std'])@coefficient+fit['target_mean'])
        if guard: guard.check()
    return np.concatenate(values)
