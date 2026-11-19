"""Train-only intermediate-day prediction with an unchanged endpoint model.

The optional auxiliary head learns ordinary Q means around the known D-2
anchor. It shares only the historical encoder; it is not a seven-day signed
component model or a physical hydrograph constraint.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

from . import output_aligned_components as core_api

AUXILIARY_LEADS=(2,3,4,5,6)


def calendar_features(issue):
    issue=np.asarray(issue,dtype="datetime64[D]")
    if issue.ndim!=1 or not len(issue) or np.isnat(issue).any():
        raise ValueError("Use finite issued dates, not future observations")
    dates=issue[:,None]+np.asarray(AUXILIARY_LEADS,dtype="timedelta64[D]")
    doy=(dates-dates.astype("datetime64[Y]")).astype(int)
    return np.stack([f(doy*2*np.pi*k/365.25) for k in (1,2) for f in (np.sin,np.cos)],axis=-1).astype(np.float32)


def prepared_auxiliary(ds,auxiliary,cutoff):
    """Validate identity/maturity and create finite, explicitly masked labels."""
    for key in ("issue","site_index","anchor"):
        np.testing.assert_array_equal(ds[key],auxiliary[key])
    dates=np.asarray(ds["issue"],dtype="datetime64[D]")[:,None]+np.asarray(AUXILIARY_LEADS,dtype="timedelta64[D]")
    np.testing.assert_array_equal(dates,auxiliary["target_date"])
    np.testing.assert_array_equal(dates+np.timedelta64(2,"D"),auxiliary["maturity"])
    valid=np.asarray(auxiliary["observation_valid"],bool)
    y=np.asarray(auxiliary["y"],float)
    scale=np.asarray(auxiliary["scale"],float)
    weight=np.asarray(auxiliary["weight"],float)
    boundary=np.datetime64(cutoff,"D")
    if (np.isnat(boundary) or valid.shape!=(len(dates),5) or y.shape!=valid.shape
            or weight.shape!=valid.shape or scale.shape!=(len(dates),)
            or not np.isfinite(scale).all() or (scale<=0).any()
            or not np.isfinite(weight).all() or (weight<0).any()
            or (weight[~valid]!=0).any() or (weight[valid]<=0).any()
            or not np.isfinite(y[valid]).all() or (y[valid]<0).any()
            or (auxiliary["maturity"][valid]>boundary).any()):
        raise ValueError("Auxiliary labels need positive scales, valid support and mature dates")
    # Check the promised per-basin/per-lead total weight, not only global sum.
    sites=np.asarray(ds["site_index"],int)
    count=int(sites.max())+1
    if set(np.unique(sites))!=set(range(count)):
        raise ValueError("Use all declared basin indices")
    for j in range(5):
        total=np.bincount(sites,weights=weight[:,j],minlength=count)/len(sites)
        np.testing.assert_allclose(total,np.full(count,1/count),rtol=2e-7,atol=1e-9)
    target=np.where(valid,y/scale[:,None],0.)
    return dict(calendar=torch.from_numpy(calendar_features(ds["issue"])),
        anchor_R=torch.tensor(ds["anchor"]/scale,dtype=torch.float32),
        target_R=torch.tensor(target,dtype=torch.float32),weight=torch.tensor(weight,dtype=torch.float32))


class DailyAuxiliary(nn.Module):
    """Keep the original core; auxiliary parameters never enter inference."""
    def __init__(self,core,*,seed,state_width=77,widths=(96,32)):
        super().__init__()
        if not hasattr(core,"encoder") or len(widths)!=2 or min(widths)<1 or state_width<1:
            raise ValueError("A compatible historical core and declared head widths are required")
        self.core=core
        self.state_width=int(state_width)
        self.widths=tuple(widths)
        # 32 history + state + 20 weather + 10 masks + 4 calendar + lead + anchor.
        inputs=32+self.state_width+36
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed)+41108)
            self.auxiliary=nn.Sequential(nn.Linear(inputs,widths[0]),nn.ReLU(),
                nn.Linear(widths[0],widths[1]),nn.ReLU(),nn.Linear(widths[1],1))
            nn.init.zeros_(self.auxiliary[-1].weight)
            nn.init.zeros_(self.auxiliary[-1].bias)
        self.register_buffer("prefix",torch.arange(10)[None,:] <
                             (torch.tensor(AUXILIARY_LEADS)[:,None]+3),persistent=False)
        self.register_buffer("lead_coordinate",(torch.tensor(AUXILIARY_LEADS,dtype=torch.float32)-1)/6,persistent=False)

    def forward(self,*inputs):
        return self.core(*inputs)

    def auxiliary_features(self,hidden,inputs,calendar,anchor_R):
        n=len(hidden)
        if (hidden.shape!=(n,32) or len(inputs)!=7 or inputs[1].shape!=(n,self.state_width)
                or inputs[4].shape!=(n,26) or calendar.shape!=(n,5,4) or anchor_R.shape!=(n,)):
            raise ValueError("Aligned historical state and declared same-origin weather are required")
        weather=inputs[4][:,6:].reshape(n,1,10,2).expand(-1,5,-1,-1)
        weather=torch.where(self.prefix[None,:,:,None],weather,torch.zeros_like(weather)).flatten(2)
        mask=self.prefix.to(hidden.dtype).unsqueeze(0).expand(n,-1,-1)
        parts=(hidden[:,None,:].expand(-1,5,-1),inputs[1][:,None,:].expand(-1,5,-1),weather,mask,calendar,
               self.lead_coordinate[None,:,None].expand(n,-1,-1),anchor_R[:,None,None].expand(-1,5,-1))
        return torch.cat(parts,dim=-1)

    def forward_training(self,inputs,calendar,anchor_R):
        hidden=[]
        def capture(module,args,result):
            hidden.append(result[1][0][-1])
        handle=self.core.encoder.register_forward_hook(capture)
        try:
            raw=self.core(*inputs)
        finally:
            handle.remove()
        if len(hidden)!=1:
            raise ValueError("The historical encoder must run exactly once")
        feature=self.auxiliary_features(hidden[0],inputs,calendar,anchor_R)
        delta=self.auxiliary(feature).squeeze(-1)
        return raw,torch.clamp(anchor_R[:,None]+delta,min=0.)

    def training_specification(self):
        return dict(core=self.core.specification(),auxiliary_leads=AUXILIARY_LEADS,
            state_width=self.state_width,widths=self.widths,dropout=0.,
            known_anchor="Q(D-2)",auxiliary_scale="mean of frozen endpoint scales",
            shared_core_parameters="historical encoder only",inference_uses_auxiliary=False)


def auxiliary_loss(point,target,weight):
    if point.shape!=target.shape or point.shape!=weight.shape or point.ndim!=2 or point.shape[1]!=5:
        raise ValueError("Five aligned auxiliary targets and weights are required")
    return ((point-target).square()*weight).mean()


def train_epoch(model,optimizer,inputs,target,weight,auxiliary,rng,guard,*,coefficient=1.):
    if not isinstance(model,DailyAuxiliary) or not math.isfinite(coefficient) or coefficient<0:
        raise ValueError("Declare a nonnegative auxiliary coefficient")
    if coefficient==0:
        # No auxiliary call, labels, RNG draw or gradient touches the old path.
        return core_api.train_epoch(model.core,optimizer,inputs,target,weight,rng,guard)
    n=len(target)
    if any(len(v)!=n for v in auxiliary.values()):
        raise ValueError("Auxiliary rows must match the unchanged core rows")
    model.train()
    order=rng.permutation(n)
    total=main_total=aux_total=0.
    clipped=aux_clipped=batches=0
    maximum_norm=maximum_aux_norm=0.
    for start in range(0,n,128):
        take=torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        sample=[x[take] for x in inputs]
        raw,point=model.forward_training(sample,auxiliary["calendar"][take],auxiliary["anchor_R"][take])
        main=(core_api.loss_elements(model.core,raw,target[take],sample[-1])*weight[take,None]).mean()
        extra=auxiliary_loss(point,auxiliary["target_R"][take],auxiliary["weight"][take])
        loss=main+coefficient*extra
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite core/auxiliary training loss")
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.core.parameters(),1.))
        aux_norm=float(torch.nn.utils.clip_grad_norm_(model.auxiliary.parameters(),1.))
        if not np.isfinite(norm+aux_norm):
            raise FloatingPointError("Nonfinite training gradient")
        clipped+=int(norm>1.)
        aux_clipped+=int(aux_norm>1.)
        maximum_norm=max(maximum_norm,norm)
        maximum_aux_norm=max(maximum_aux_norm,aux_norm)
        optimizer.step()
        total+=float(loss.detach())*len(take)
        main_total+=float(main.detach())*len(take)
        aux_total+=float(extra.detach())*len(take)
        batches+=1
        if start%1024==0:
            guard.check()
    return dict(loss=total/n,main_loss=main_total/n,auxiliary_loss=aux_total/n,coefficient=coefficient,
        clipped_batches=clipped,auxiliary_clipped_batches=aux_clipped,batches=batches,
        maximum_gradient_norm=maximum_norm,maximum_auxiliary_gradient_norm=maximum_aux_norm)
