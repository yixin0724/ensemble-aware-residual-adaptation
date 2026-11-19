"""Scientific contracts for signed occurrence/magnitude supervision."""
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from runoff_response import conditional as c
from runoff_response import models as old


class DummyGuard:
    def check(self): return {}


def small_data():
    rng = np.random.default_rng(13)
    n = 12
    ds = dict(state=rng.normal(size=(n,77)).astype('float32'), season=rng.normal(size=(n,2,4)).astype('float32'),
              path1=rng.normal(size=(n,14)).astype('float32'), path7=rng.normal(size=(n,26)).astype('float32'),
              base_state=rng.normal(size=(n,2,3)).astype('float32'), base=np.ones((n,2)), scale=np.ones((n,2)),
              y=np.maximum(0.,rng.normal(1.,3.,(n,2))), q90=np.full((n,2),4.))
    return ds, old.tensors(ds,rng.normal(size=(n,64,6)).astype('float32'))


class ConditionalContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_finite_distribution_has_correct_stationary_mean(self):
        # A known three-point distribution; compute expectation without Monte Carlo.
        probabilities = torch.tensor([.8,.15,.05],dtype=torch.float64)
        residual = torch.tensor([[0.,0.],[3.,3.],[-2.,-2.]],dtype=torch.float64)
        raw = torch.tensor([math.atanh(.1), *np.log([.8,.15,.05]),
                            math.log(math.expm1(2.)), math.log(math.expm1(1.))],
                           dtype=torch.float64,requires_grad=True)
        output = raw[None,None,:].expand(3,2,6)
        center,p,magnitude,tail = c.decode(output)
        torch.testing.assert_close(center+tail,torch.full((3,2),.35,dtype=torch.float64),atol=1e-12,rtol=0)
        loss = (c.loss_elements(output,residual,'conditional').mean(1)*probabilities).sum()
        loss.backward()
        torch.testing.assert_close(raw.grad,torch.zeros_like(raw),atol=1e-12,rtol=0)
        self.assertGreater(float(tail[0,0].detach()),0.)  # A zero realized excess may have nonzero conditional mean.

    def test_no_event_does_not_push_conditional_magnitudes_to_zero(self):
        raw = torch.randn(4,2,6,dtype=torch.float64,requires_grad=True)
        c.loss_elements(raw,torch.zeros(4,2,dtype=torch.float64),'conditional').mean().backward()
        torch.testing.assert_close(raw.grad[...,4:],torch.zeros_like(raw.grad[...,4:]),atol=0,rtol=0)
        self.assertGreater(float(raw.grad[...,1:4].abs().sum()),0.)

    def test_exact_initial_base_and_information_boundary_after_training(self):
        ds,inputs = small_data()
        for kind in c.KINDS:
            torch.manual_seed(20)
            model = c.ConditionalResponseModel(kind)
            np.testing.assert_array_equal(c.predict(model,inputs,ds),ds['base'])
            optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-4)
            target = c.training_targets(ds,model)
            c.train_epoch(model,optimizer,inputs,target,torch.ones(len(target)),np.random.default_rng(7),DummyGuard())
            self.assertFalse(np.array_equal(c.predict(model,inputs,ds),ds['base']))
            self.assertTrue(c.verify_inference_contract(model,inputs,ds)['d1_prefix_isolated'])
            with torch.no_grad():
                center,p,a,tail = c.decode(model(*inputs))
                self.assertTrue(bool((center.abs()<=1).all() and (a>0).all() and (p>0).all()))

    def test_factory_keeps_old_training_update_exact(self):
        ds,inputs = small_data()
        weight = torch.linspace(.5,1.5,len(ds['y']))
        for kind in ('split','sum_mse','sum_huber'):
            torch.manual_seed(41)
            first = old.ResponseModel(kind,'separate_heads')
            second = c.build_model(dict(kind=kind,architecture='separate_heads'))
            second.load_state_dict(first.state_dict())
            optimizer1 = torch.optim.AdamW(first.parameters(),lr=.003,weight_decay=1e-4)
            optimizer2 = torch.optim.AdamW(second.parameters(),lr=.003,weight_decay=1e-4)
            old.train_epoch(first,optimizer1,inputs,old.training_targets(ds,kind),weight,np.random.default_rng(14),DummyGuard())
            c.train_epoch(second,optimizer2,inputs,c.training_targets(ds,second),weight,np.random.default_rng(14),DummyGuard())
            for name,value in first.state_dict().items():
                torch.testing.assert_close(value,second.state_dict()[name],atol=0,rtol=0)
            np.testing.assert_array_equal(old.predict(first,inputs,ds),c.predict(second,inputs,ds))


if __name__=='__main__': unittest.main()
