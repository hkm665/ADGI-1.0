import copy
import unittest
from adgi.experiment_design import design_discriminating_observations

BASE = {
 "source_context":{"variables":{"x":{"meaning":"load","unit":"u"},"y":{"meaning":"setting","unit":"level"}}},
 "target_context":{"variables":{"a":{"meaning":"load","unit":"u"},"b":{"meaning":"setting","unit":"level"}}},
 "variable_mapping":{"x":"a","y":"b"},
 "source_model":{"coefficients":{"x":1,"y":1},"intercept":0},
 "target_observations":[
  {"id":"m1","state":{"a":0,"b":0},"value":0,"source":"test"},
  {"id":"m2","state":{"a":1,"b":0},"value":1,"source":"test"},
  {"id":"m3","state":{"a":0,"b":1},"value":1,"source":"test"},
  {"id":"m4","state":{"a":2,"b":3},"value":4,"source":"test"}]
}

class ExperimentDesignTests(unittest.TestCase):
 def test_generates_discriminating_states_for_competing_models(self):
  r=design_discriminating_observations(BASE, points_per_variable=5, top_k=5)
  self.assertEqual(r['status'],'designs_generated')
  self.assertGreaterEqual(len(r['candidate_models']),2)
  self.assertTrue(r['proposed_observations'])
  self.assertTrue(all(x['requires_external_measurement'] for x in r['proposed_observations']))
  self.assertTrue(all(x['disagreement'] != '0' for x in r['proposed_observations']))
 def test_does_not_claim_to_execute_experiment(self):
  r=design_discriminating_observations(BASE)
  self.assertIn('does not execute experiments', ' '.join(r['limitations']))
  self.assertIn('requires_external_measurement', r['proposed_observations'][0])
 def test_no_competing_models_returns_no_design(self):
  d=copy.deepcopy(BASE)
  for o in d['target_observations']:
   a=o['state']['a']; b=o['state']['b']; o['value']=a+b
  r=design_discriminating_observations(d)
  self.assertEqual(r['status'],'no_competing_models')
  self.assertEqual(r['proposed_observations'],[])
 def test_invalid_grid_size_rejected(self):
  with self.assertRaises(Exception): design_discriminating_observations(BASE, points_per_variable=1)
 def test_extrapolation_is_explicit(self):
  r=design_discriminating_observations(BASE, extrapolation=__import__('fractions').Fraction(1), top_k=100)
  self.assertIn('extrapolation', {x['design_scope'] for x in r['proposed_observations']})

if __name__ == '__main__': unittest.main()
