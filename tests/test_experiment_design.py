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

 def test_active_probe_selection_maximizes_information_gain_not_raw_spread(self):
  from fractions import Fraction
  import adgi.autonomous_discovery as module
  hypotheses=[{"generated_features":[f"h{i}"],"coefficients":{"a":1}} for i in range(1,5)]
  original=module._predict_survivor
  try:
   def fake_predict(candidate, expanded):
    idx=int(candidate["generated_features"][0][1:])
    if expanded["a"] == Fraction(0):
     return Fraction(100 if idx == 4 else 0)
    return Fraction(1 if idx in (3,4) else 0)
   module._predict_survivor=fake_predict
   result=module._design_probe(["a"],hypotheses,[{"a":Fraction(0)},{"a":Fraction(1)}],False,[])
  finally:
   module._predict_survivor=original
  ranked=result["ranked_alternatives"]
  self.assertEqual(ranked[0]["state"]["a"],"1")
  self.assertAlmostEqual(ranked[0]["expected_information_gain_bits"],1.0)
  self.assertAlmostEqual(ranked[1]["expected_information_gain_bits"],0.8112781244591328)
  self.assertEqual(ranked[0]["information_gain_assumptions"]["prior"],
                   "uniform_over_distinct_candidate_hypotheses")
  self.assertEqual(ranked[0]["information_gain_assumptions"]["observation_model"],
                   "deterministic_exact_no_measurement_noise")

 def test_information_gain_zero_when_all_hypotheses_predict_same_outcome(self):
  from fractions import Fraction
  from adgi.autonomous_discovery import _deterministic_information_gain
  result=_deterministic_information_gain({"h1":Fraction(2),"h2":Fraction(2),"h3":Fraction(2)})
  self.assertEqual(result["bits"],0.0)
  self.assertEqual(len(result["outcome_partition"]),1)


if __name__ == '__main__': unittest.main()

 def test_active_probe_selection_maximizes_information_gain_not_raw_spread(self):
  from fractions import Fraction
  import adgi.autonomous_discovery as module
  hypotheses=[{"generated_features":[f"h{i}"],"coefficients":{"a":1}} for i in range(1,5)]
  original=module._predict_survivor
  try:
   def fake_predict(candidate, expanded):
    idx=int(candidate["generated_features"][0][1:])
    if expanded["a"] == Fraction(0):
     return Fraction(100 if idx == 4 else 0)
    return Fraction(1 if idx in (3,4) else 0)
   module._predict_survivor=fake_predict
   result=module._design_probe(["a"],hypotheses,[{"a":Fraction(0)},{"a":Fraction(1)}],False,[])
  finally:
   module._predict_survivor=original
  ranked=result["ranked_alternatives"]
  self.assertEqual(ranked[0]["state"]["a"],"1")
  self.assertAlmostEqual(ranked[0]["expected_information_gain_bits"],1.0)
  self.assertAlmostEqual(ranked[1]["expected_information_gain_bits"],0.8112781244591328)
  self.assertEqual(ranked[0]["information_gain_assumptions"]["prior"],
                   "uniform_over_distinct_candidate_hypotheses")
  self.assertEqual(ranked[0]["information_gain_assumptions"]["observation_model"],
                   "deterministic_exact_no_measurement_noise")

 def test_information_gain_zero_when_all_hypotheses_predict_same_outcome(self):
  from fractions import Fraction
  from adgi.autonomous_discovery import _deterministic_information_gain
  result=_deterministic_information_gain({"h1":Fraction(2),"h2":Fraction(2),"h3":Fraction(2)})
  self.assertEqual(result["bits"],0.0)
  self.assertEqual(len(result["outcome_partition"]),1)
