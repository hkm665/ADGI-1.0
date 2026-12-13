import unittest
from adgi.context_transfer import assess_context_transfer

BASE = {
 "source_context":{"variables":{"x":{"meaning":"throughput","unit":"items/hour"}}},
 "target_context":{"variables":{"q":{"meaning":"throughput","unit":"items/hour"}}},
 "variable_mapping":{"x":"q"}, "source_model":{"coefficients":{"x":2},"intercept":5},
 "target_observations":[{"id":"a","state":{"q":1},"value":7},{"id":"b","state":{"q":2},"value":9}]
}

class ContextTransferTests(unittest.TestCase):
 def test_direct_parameter_match_is_only_conditional(self):
  r=assess_context_transfer(BASE)
  self.assertEqual(r['status'],'conditional_source_parameters_match_target_sample')
  self.assertEqual(r['parameter_status'],'matched_on_supplied_sample')
  self.assertTrue(r['transfer_allowed'])
 def test_same_form_but_changed_parameters_reject_direct_reuse(self):
  d={**BASE,'target_observations':[{'state':{'q':1},'value':8},{'state':{'q':2},'value':11}]}
  r=assess_context_transfer(d)
  self.assertEqual(r['status'],'conditional_structure_may_transfer_parameters_not_portable')
  self.assertEqual(r['parameter_status'],'rejected_for_direct_portability')
  self.assertEqual(r['target_match_count'],0)
 def test_semantic_mismatch_blocks_transfer(self):
  d={**BASE,'target_context':{'variables':{'q':{'meaning':'customer_count','unit':'items/hour'}}}}
  r=assess_context_transfer(d)
  self.assertFalse(r['transfer_allowed'])
  self.assertEqual(r['status'],'rejected_incompatible_context')
 def test_unit_mismatch_blocks_transfer(self):
  d={**BASE,'target_context':{'variables':{'q':{'meaning':'throughput','unit':'items/day'}}}}
  r=assess_context_transfer(d)
  self.assertFalse(r['transfer_allowed'])
  self.assertIn('unit_mismatch',[x['type'] for x in r['compatibility_issues']])
 def test_no_target_data_remains_unverified(self):
  d={**BASE,'target_observations':[]}
  r=assess_context_transfer(d)
  self.assertEqual(r['parameter_status'],'unverified')
  self.assertEqual(r['status'],'conditional_insufficient_target_evidence')
 def test_non_bijective_mapping_rejected(self):
  d={**BASE,'variable_mapping':{'x':'missing'}}
  with self.assertRaises(Exception): assess_context_transfer(d)

if __name__=='__main__': unittest.main()
