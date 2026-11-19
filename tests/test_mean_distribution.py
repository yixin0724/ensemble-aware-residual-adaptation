"""Check density equivalence, genuine moments, gradients and unchanged MSE controls."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from runoff_response import distribution as previous,initialization as ordinary,mean_distribution as d
from test_conditional import DummyGuard,small_data


class MeanDistributionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_equivalent_old_densities_and_independent_gaussian(self):
        for density,k,fields in (('gmm',4,3),('cmal',3,4)):
            torch.manual_seed(1901)
            raw=torch.randn(11,2,k*fields,dtype=torch.float64)
            y=torch.randn(11,2,dtype=torch.float64)*3
            p=d.distribution_parameters(raw,density,k)
            old=raw.clone()
            old[...,:k]=p['location']
            if density=='gmm':old[...,k:2*k]=torch.log(p['scale']-1e-5)
            torch.testing.assert_close(d.loss_elements(raw,y,density,k),previous.loss_elements(old,y,density,k),rtol=2e-12,atol=2e-12)
            torch.testing.assert_close(d.mixture_mean(raw,density,k),previous.mixture_mean(old,density,k),rtol=2e-12,atol=2e-12)
            if density=='gmm':
                means,latent,logits=raw.split(k,-1)
                reference=torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=logits),
                    torch.distributions.Normal(means,torch.logaddexp(latent,torch.zeros_like(latent))+1e-5))
                torch.testing.assert_close(d.loss_elements(raw,y,density,k),-reference.log_prob(y),rtol=2e-12,atol=2e-12)
                torch.testing.assert_close(d.mixture_mean(raw,density,k),reference.mean,rtol=2e-12,atol=2e-12)

    def test_cmal_density_integrates_to_emitted_component_means(self):
        nodes,weights=np.polynomial.legendre.leggauss(256)
        for taus in ([.15],[.5],[.85],[.2,.5,.8]):
            k=len(taus)
            means=np.linspace(-1.,2.,k)
            scale=np.linspace(.3,1.4,k)
            tau=np.asarray(taus)
            logits=np.linspace(-1.,1.,k)
            locations=means-scale*(1-2*tau)/(tau*(1-tau))
            raw=torch.tensor(np.concatenate((means,np.log(np.expm1(2*(scale-1e-5)))/2,
                np.log((tau-1e-5)/(1-1e-5-tau)),logits)),dtype=torch.float64)
            cuts=[float(np.min(locations-40*scale/(1-tau))),*sorted(locations),float(np.max(locations+40*scale/tau))]
            mass,moment=0.,0.
            for left,right in zip(cuts[:-1],cuts[1:]):
                x=(nodes+1)*(right-left)/2+left
                density=torch.exp(-d.loss_elements(raw[None,:].expand(len(x),-1),torch.tensor(x),'cmal',k)).numpy()
                mass+=float(np.sum(weights*density)*(right-left)/2)
                moment+=float(np.sum(weights*density*x)*(right-left)/2)
            pi=np.exp(logits-logits.max());pi/=pi.sum()
            expected=float(np.sum(pi*means))
            self.assertAlmostEqual(mass,1.,places=11)
            self.assertAlmostEqual(moment,expected,places=10)
            self.assertAlmostEqual(float(d.mixture_mean(raw,'cmal',k)),expected,places=12)

    def test_gradients_and_large_scale_logits_are_finite(self):
        for density,k,fields in (('gmm',3,3),('cmal',3,4)):
            torch.manual_seed(1902)
            raw=torch.randn(2,1,k*fields,dtype=torch.float64,requires_grad=True)
            target=torch.tensor([[9.],[-13.]],dtype=torch.float64)
            self.assertTrue(torch.autograd.gradcheck(lambda x:d.loss_elements(x,target,density,k),(raw,)))
            for dtype in (torch.float32,torch.float64):
                extreme=torch.zeros(2,2,k*fields,dtype=dtype)
                extreme[...,:k]=torch.tensor([-50.,0.,70.])
                extreme[...,k:2*k]=torch.tensor([-1000.,0.,1000.])
                extreme[...,-k:]=torch.tensor([-1000.,0.,1000.])
                if density=='cmal':extreme[...,2*k:3*k]=torch.tensor([-1000.,0.,1000.])
                extreme.requires_grad_()
                score=d.loss_elements(extreme,torch.zeros(2,2),density,k)
                score.sum().backward()
                self.assertTrue(bool(torch.isfinite(score).all() and torch.isfinite(extreme.grad).all()))
                params=d.distribution_parameters(extreme,density,k)
                torch.testing.assert_close(params['probability'].sum(-1),torch.ones(2,2,dtype=torch.float64),atol=1e-15,rtol=0)
                self.assertLess(float(params['scale'].detach().max()),1001.)
                self.assertTrue(bool(torch.isfinite(d.mixture_mean(extreme,density,k)).all()))
        with self.assertRaises(ValueError):
            d.build_model(dict(family='mean_distribution',density='cmal',parameterization='softplus_scale'))
        with self.assertRaises(FloatingPointError):
            d.loss_elements(torch.tensor([float('nan'),0.,0.]),torch.tensor(0.),'gmm',1)

    def test_initial_base_scale_capacity_reload_and_information_scope(self):
        ds,x=small_data();x[0]=x[0].repeat(1,2,1)
        for density,k,count in (('gmm',10,72060),('cmal',3,70872)):
            torch.manual_seed(1903)
            model=d.build_model(dict(family='mean_distribution',density=density,components=k,target_noise=.05,
                context_length=128,initial_forget_bias=3))
            self.assertEqual(sum(p.numel() for p in model.parameters()),count)
            np.testing.assert_array_equal(d.predict(model,x,ds),ds['base'])
            with torch.no_grad():
                p=d.distribution_parameters(model(*x),density,k)
                np.testing.assert_allclose(p['scale'][0,0],np.geomspace(.25,4.,k),rtol=1e-7)
                self.assertTrue(bool((p['component_mean']==0).all()))
            optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-4)
            d.train_epoch(model,optimizer,x,d.training_targets(ds,model),torch.ones(len(ds['y'])),np.random.default_rng(1904),DummyGuard())
            self.assertFalse(np.array_equal(d.predict(model,x,ds),ds['base']))
            restored=d.build_model(model.specification());restored.load_state_dict(model.state_dict())
            np.testing.assert_array_equal(d.predict(model,x,ds),d.predict(restored,x,ds))
            self.assertTrue(d.verify_inference_contract(restored,x,ds)['inference_independent_of_labels'])
            with self.assertRaises(ValueError):restored(x[0][:,:64],*x[1:])

    def test_two_mse_controls_preserve_original_updates(self):
        ds,x=small_data();x[0]=x[0].repeat(1,2,1)
        specs=[dict(family='response',kind='plain_mse',architecture='shared',widths=[192,32],context_length=128,initial_forget_bias=3),
            dict(family='conditional',kind='product_mse',widths=[96,32],context_length=128,initial_forget_bias=3)]
        for spec,count in zip(specs,(70146,70540)):
            torch.manual_seed(1905);a=ordinary.build_model(spec)
            torch.manual_seed(1905);b=d.build_model(spec)
            self.assertEqual(sum(p.numel() for p in b.parameters()),count)
            oa=torch.optim.AdamW(a.parameters(),lr=.003,weight_decay=1e-4)
            ob=torch.optim.AdamW(b.parameters(),lr=.003,weight_decay=1e-4)
            for seed in (1906,1907):
                ordinary.train_epoch(a,oa,x,ordinary.training_targets(ds,a),torch.ones(len(ds['y'])),np.random.default_rng(seed),DummyGuard())
                d.train_epoch(b,ob,x,d.training_targets(ds,b),torch.ones(len(ds['y'])),np.random.default_rng(seed),DummyGuard())
                for key,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[key],atol=0,rtol=0)
            np.testing.assert_array_equal(ordinary.predict(a,x,ds),d.predict(b,x,ds))
            self.assertTrue(d.verify_inference_contract(b,x,ds)['d1_prefix_isolated'])


if __name__=='__main__':unittest.main()
