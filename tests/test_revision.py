import unittest,numpy as np,torch
from hbmsc.deconfsurv import _cox_nll_and_grad
from hbmsc.uncertainty import calibrated_mu
from deep import torch_cox_loss_risk
from features import encode,genes
import pandas as pd
class Revision(unittest.TestCase):
 def test_risk(self):
  t=np.array([2,1,2,2,4]);e=np.array([1,0,0,1,1])
  X=np.arange(10).reshape(5,2)*.1
  b=np.array([.35,-.5])
  val,der=_cox_nll_and_grad(b,X,t,e)
  ref=np.mean([np.log(np.exp(X[t>=a]@b).sum())-x@b for a,x in zip(t[e==1],X[e==1])])
  self.assertAlmostEqual(val,ref)
  self.assertAlmostEqual(val,_cox_nll_and_grad(b,X[::-1],t[::-1],e[::-1])[0])
  eta=torch.tensor(X@b,requires_grad=True)
  nll=torch_cox_loss_risk(eta,torch.tensor(e),torch.tensor(t[None,:]>=t[:,None],dtype=torch.float64))
  nll.backward()
  self.assertAlmostEqual(nll.item(),ref)
  np.testing.assert_allclose(eta.grad.numpy()@X,der,atol=1e-9)
 def test_uncertainty(self):
  d=np.zeros((2,19));v=np.ones(19)*.1
  a=calibrated_mu(d,v,np.ones_like(d),np.array([0,.2]))
  self.assertGreater(a[2,1]-a[1,1],a[2,0]-a[1,0])
 def test_rank_one(self):
  v=np.array([1.,2.,3.]);u=np.array([.2,.6,.4])
  D=np.diag(1/v)
  np.testing.assert_allclose(D-np.outer(D@u,D@u)/(1+u@D@u),np.linalg.inv(np.diag(v)+np.outer(u,u)))
 def test_feature_order(self):
  d=pd.DataFrame([np.arange(len(genes))],columns=genes)
  self.assertAlmostEqual(encode(d).mod_PDAC8_r.iloc[0],3.5)
