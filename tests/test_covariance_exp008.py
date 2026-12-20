import unittest
from unittest.mock import patch
import numpy as np
from experiments.causal_transportability.run_covariance_exp008 import _cov,_phi,_ratio_phi,_folds,_weights,_one,SCENARIOS

class CovarianceShiftTests(unittest.TestCase):
 def test_covariances_are_positive_definite(self):
  for name in ('base','moderate','severe'):
   self.assertGreater(np.linalg.eigvalsh(_cov(name)).min(),0)
 def test_quadratic_basis_has_15_columns(self):
  z=_phi(np.ones((2,4)))
  self.assertEqual(z.shape,(2,15))
  self.assertEqual(_ratio_phi(np.ones((2,4)),'linear').shape,(2,5))
 def test_crossfit_weights_positive_finite(self):
  r=np.random.default_rng(12); xs=r.multivariate_normal(np.zeros(4),_cov('base'),500); xt=r.multivariate_normal(np.zeros(4),_cov('severe'),500)
  w=_weights(xs,xt,'quadratic',True,r)
  self.assertEqual(len(w),500); self.assertTrue(np.all(np.isfinite(w))); self.assertTrue(np.all(w>0))
 def test_duplicate_bootstrap_units_stay_in_same_fold(self):
  g=np.array([1,1,1,2,2,3,3,3,4,4]); f=_folds(len(g),np.random.default_rng(9),g)
  for v in np.unique(g): self.assertEqual(len(np.unique(f[g==v])),1)
 def test_bootstrap_preserves_ratio_fit_mode(self):
  for cf in (False,True):
   with patch('experiments.causal_transportability.run_covariance_exp008._estimate',return_value=(.2,100.,2.)) as m:
    _one(17,SCENARIOS['moderate_covariance_shift'],'linear',cf,30)
    self.assertEqual(m.call_count,31)
    for call in m.call_args_list: self.assertEqual(call.args[5],cf)
if __name__=='__main__': unittest.main()
