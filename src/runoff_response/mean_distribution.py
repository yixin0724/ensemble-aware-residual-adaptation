"""Finite density reparameterizations; original implementations remain unchanged.

GMM uses a softplus standard deviation. CMAL emits component means and maps
them to asymmetric-Laplace locations for likelihood evaluation. These preserve
the per-input density families, not finite-network functions or optimization.
"""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import distribution
from .distribution import noisy_target,training_targets

PARAMETERIZATIONS={'gmm':'softplus_scale','cmal':'component_mean'}


class MeanDistributionResponse(distribution.DistributionResponse):
    def __init__(self,density='gmm',components=10,parameterization=None,**kwargs):
        if density not in PARAMETERIZATIONS:
            raise ValueError(density)
        expected=PARAMETERIZATIONS[density]
        if parameterization is not None and parameterization!=expected:
            raise ValueError('Parameterization does not match density')
        super().__init__(density=density,components=components,**kwargs)
        self.parameterization=expected
        if density=='gmm':
            scales=torch.logspace(math.log10(.25),math.log10(4.),components,dtype=torch.float64)
            initial=torch.log(torch.expm1(scales-self.epsilon))
            with torch.no_grad():
                for head in self.heads:
                    head[-1].bias[components:2*components].copy_(initial)

    def specification(self):
        return {**super().specification(),'family':'mean_distribution','parameterization':self.parameterization}


def build_model(specification):
    spec=dict(specification)
    if spec.get('family','response')!='mean_distribution':
        return distribution.build_model(spec)
    spec.pop('family')
    if spec.pop('information','forecast')!='forecast':
        raise ValueError('The declared forecast information condition is required')
    return MeanDistributionResponse(**spec)


def distribution_parameters(output,density,components,epsilon=1e-5):
    fields=3 if density=='gmm' else 4 if density=='cmal' else 0
    if not fields or output.shape[-1]!=components*fields:
        raise ValueError('Density output shape does not match its specification')
    if not bool(torch.isfinite(output).all()):
        raise FloatingPointError('Nonfinite mixture logits')
    parts=output.double().split(components,dim=-1)
    mean=parts[0]
    log_probability=F.log_softmax(parts[-1],dim=-1)
    scale=F.softplus(parts[1],beta=1 if density=='gmm' else 2)+epsilon
    result=dict(component_mean=mean,location=mean,scale=scale,
        probability=log_probability.exp(),log_probability=log_probability)
    if density=='cmal':
        tau=epsilon+(1-2*epsilon)*torch.sigmoid(parts[2])
        result['tau']=tau
        result['location']=mean-scale*(1-2*tau)/(tau*(1-tau))
    if not all(bool(torch.isfinite(result[key]).all()) for key in ('component_mean','location','scale')):
        raise FloatingPointError('Nonfinite reparameterized density')
    return result


def mixture_mean(output,density,components,epsilon=1e-5):
    p=distribution_parameters(output,density,components,epsilon)
    # Do not reconstruct eta by adding two potentially large cancelling terms.
    return (p['probability']*p['component_mean']).sum(dim=-1)


def loss_elements(output,residual,density,components,epsilon=1e-5):
    p=distribution_parameters(output,density,components,epsilon)
    error=residual.double().unsqueeze(-1)-p['location']
    if density=='gmm':
        log_density=-.5*math.log(2*math.pi)-torch.log(p['scale'])-.5*(error/p['scale']).square()
    else:
        tau=p['tau']
        rho=torch.where(error>=0,tau*error,(tau-1)*error)
        log_density=torch.log(tau)+torch.log1p(-tau)-torch.log(p['scale'])-rho/p['scale']
    return (-torch.logsumexp(p['log_probability']+log_density,dim=-1)).to(output.dtype)


def predict(model,inputs,ds,batch=256):
    if not isinstance(model,MeanDistributionResponse):
        return distribution.predict(model,inputs,ds,batch)
    model.eval()
    values=[]
    with torch.inference_mode():
        for start in range(0,len(ds['base']),batch):
            raw=model(*[x[start:start+batch] for x in inputs])
            values.append(mixture_mean(raw,model.density,model.components,model.epsilon).numpy())
    result=np.maximum(ds['base']+ds['scale']*np.concatenate(values),0.)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite density-mean runoff prediction')
    return result


def train_epoch(model,optimizer,inputs,target,weight,rng,guard):
    if not isinstance(model,MeanDistributionResponse):
        return distribution.train_epoch(model,optimizer,inputs,target,weight,rng,guard)
    model.train()
    order=rng.permutation(len(target))
    total,clipped,batches,maximum_norm=0.,0,0,0.
    for start in range(0,len(target),128):
        take=torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output=model(*[x[take] for x in inputs])
        residual=noisy_target(target[take],model.target_noise)
        loss=(loss_elements(output,residual,model.density,model.components,model.epsilon)*weight[take,None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite reparameterized negative log likelihood')
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite reparameterized gradient')
        clipped+=int(norm>1.)
        maximum_norm=max(maximum_norm,norm)
        optimizer.step()
        total+=float(loss.detach())*len(take)
        batches+=1
        if start%1024==0:guard.check()
    return dict(loss=total/len(target),clipped_batches=clipped,batches=batches,maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model,inputs,ds):
    if not isinstance(model,MeanDistributionResponse):
        return distribution.verify_inference_contract(model,inputs,ds)
    sample=[x[:128].clone() for x in inputs]
    model.eval()
    with torch.inference_mode():
        before=model(*sample)
        changed=[x.clone() for x in sample]
        changed[2][:,1]+=19.
        changed[4]*=-9.
        changed[5][:,1]+=13.
        if not torch.equal(before[:,0],model(*changed)[:,0]):
            raise AssertionError('D+1 density reads D+7-only inputs')
    small={k:v[:128] for k,v in ds.items()}
    first=predict(model,sample,small)
    without_targets={k:v for k,v in small.items() if k not in ('y','q90')}
    if not np.array_equal(first,predict(model,sample,without_targets)):
        raise AssertionError('Density inference reads target labels')
    return dict(d1_prefix_isolated=True,inference_independent_of_labels=True,
        context_length=model.context_length,initial_forget_bias=model.initial_forget_bias,
        density=model.density,components=model.components,parameterization=model.parameterization)
