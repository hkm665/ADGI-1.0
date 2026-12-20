import unittest
import numpy as np
from unittest.mock import patch
from experiments.causal_transportability.run_multivariate_exp007 import _phi,_ratio_phi,_folds,_weights,_one,SCENARIOS

class MultivariateTests(unittest.TestCase):
 def test_quadratic_basis_has_interactions(self):
  z=_phi(np.array([[1.,2.,3.,4.]]))
  self.assertEqual(z.shape,(1,15))
  self.assertAlmostEqual(z[0,10],2.0)
 def test_linear_domain_basis_dimension(self):
  self.assertEqual(_ratio_phi(np.zeros((3,4)),"linear").shape,(3,5))
 def test_crossfit_weights_positive_finite(self):
  r=np.random.default_rng(5); xs=r.multivariate_normal(np.zeros(4),np.eye(4),300); xt=r.multivariate_normal(np.ones(4)*.2,np.eye(4),300)
  w=_weights(xs,xt,"linear",True,r)
  self.assertEqual(len(w),300); self.assertTrue(np.all(np.isfinite(w))); self.assertTrue(np.all(w>0))
 def test_duplicate_bootstrap_units_stay_in_same_fold(self):
  g=np.array([1,1,1,2,2,3,3,3,4,4]); f=_folds(len(g),np.random.default_rng(9),g)
  for v in np.unique(g): self.assertEqual(len(np.unique(f[g==v])),1)
 def test_bootstrap_preserves_ratio_fit_mode(self):
  for cf in (False,True):
   with patch("experiments.causal_transportability.run_multivariate_exp007._estimate",return_value=(.2,100.,2.)) as m:
    _one(17,SCENARIOS["moderate_correlated_shift"],"linear",cf,30)
    self.assertEqual(m.call_count,31)
    for call in m.call_args_list: self.assertEqual(call.args[5],cf)
if __name__=="__main__": unittest.main()
