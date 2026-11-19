"""Explicit ordinary forget-gate initialization; predictive math is unchanged.

The hidden-side forget bias follows NeuralHydrology's documented setting.
The input-side bias retains PyTorch initialization. This is not a new model
component and does not guarantee useful memory or better point predictions.
"""
import math
import numbers

import torch

from . import contextual
from .contextual import predict,train_epoch,training_targets


class InitialForgetBias:
    def __init__(self,*args,initial_forget_bias=None,**kwargs):
        if initial_forget_bias is not None:
            if isinstance(initial_forget_bias,bool) or not isinstance(initial_forget_bias,numbers.Real) or not math.isfinite(initial_forget_bias):
                raise ValueError('initial_forget_bias must be finite or None')
            initial_forget_bias=float(initial_forget_bias)
        super().__init__(*args,**kwargs)
        self.initial_forget_bias=initial_forget_bias
        if initial_forget_bias is not None:
            width=self.encoder.hidden_size
            with torch.no_grad():
                self.encoder.bias_hh_l0[width:2*width].fill_(initial_forget_bias)

    def specification(self):
        return {**super().specification(),'initial_forget_bias':self.initial_forget_bias}


class InitializedConditional(InitialForgetBias,contextual.ContextConditional):
    pass


class InitializedAmplitude(InitialForgetBias,contextual.ContextAmplitude):
    pass


class InitializedResponse(InitialForgetBias,contextual.ContextResponse):
    pass


def build_model(specification):
    spec=dict(specification)
    if spec.pop('information','forecast')!='forecast':
        raise ValueError('This runner supports the forecast information condition')
    family=spec.pop('family','response')
    classes=dict(conditional=InitializedConditional,amplitude=InitializedAmplitude,response=InitializedResponse)
    if family not in classes:raise ValueError(family)
    return classes[family](**spec)


def verify_inference_contract(model,inputs,ds):
    return {**contextual.verify_inference_contract(model,inputs,ds),'initial_forget_bias':model.initial_forget_bias}
