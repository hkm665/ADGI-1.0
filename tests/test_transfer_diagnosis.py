import copy
import unittest
from adgi.transfer_diagnosis import diagnose_transfer

BASE = {
 "source_context":{"variables":{"x":{"meaning":"throughput","unit":"items/hour"}}},
 "target_context":{"variables":{"q":{"meaning":"throughput","unit":"items/hour"}}},
 "variable_mapping":{"x":"q"}, "source_model":{"coefficients":{"x":2},"intercept":5},
 "target_observations":[
  {"id":"a","state":{"q":0},"value":4,"source":"measurement"},
  {"id":"b","state":{"q":1},"value":7,"source":"measurement"},
  {"id":"c","state":{"q":2},"value":10,"source":"measurement"},
  {"id":"d","state":{"q":3},"value":13,"source":"measurement"}]
}

class TransferDiagnosisTests(unittest.TestCase):
 def test_parameter_shift_candidate(self):
  r=diagnose_transfer(BASE)
  self.assertEqual(r['diagnosis'],'parameter_change_candidate')
  self.assertEqual(r['candidate_explanations'][0]['type'],'affine_parameter_shift_candidate')
 def test_structure_change_candidate(self):
  d=copy.deepcopy(BASE)
  for o in d['target_observations']:
   q=o['state']['q']; o['value']=q*q+1
  r=diagnose_transfer(d, max_added_features=1)
  self.assertEqual(r['diagnosis'],'structure_change_candidate')
  self.assertEqual(r['candidate_explanations'][0]['type'],'expanded_structure_candidate')
 def test_insufficient_evidence(self):
  d=copy.deepcopy(BASE); d['target_observations']=[]
  r=diagnose_transfer(d)
  self.assertEqual(r['diagnosis'],'insufficient_evidence')
 def test_semantic_incompatibility_stops_diagnosis(self):
  d=copy.deepcopy(BASE); d['target_context']['variables']['q']['meaning']='customer_count'
  r=diagnose_transfer(d)
  self.assertEqual(r['diagnosis'],'context_incompatible')
 def test_unexplained_by_declared_grammar(self):
  d=copy.deepcopy(BASE)
  vals=[0,1,8,27]
  for o,v in zip(d['target_observations'],vals): o['value']=v
  r=diagnose_transfer(d, max_added_features=1)
  self.assertEqual(r['diagnosis'],'unexplained_by_declared_grammar')

if __name__=='__main__': unittest.main()
