import json, tempfile, unittest
from pathlib import Path
from adgi.abstract_patterns import (AbstractPatternError, induce_abstract_patterns,
    parse_with_abstract_patterns, evaluate_abstract_patterns)
from adgi.runtime import run_workflow
ROOT=Path(__file__).resolve().parents[1]
class AbstractPatternTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.data=json.loads((ROOT/'examples/structural_discovery/alpha68_variable_slots.json').read_text())
  cls.model=induce_abstract_patterns(cls.data,min_support=3,max_window=8,max_slots=2,min_fixed=3)
 def test_discovers_two_variable_slots_without_gold(self):
  self.assertTrue(any(p['slot_positions']==[1,3] and p['width']==5 for p in self.model['patterns']))
  self.assertEqual(self.model['training_supervision'],'raw token sequences only; labels/spans/trees ignored')
  self.assertFalse(self.model['holdout_used_for_learning'])
 def test_unseen_pairings_transfer(self):
  report=evaluate_abstract_patterns(self.data,self.model)
  self.assertEqual(report['span_f1'],1.0); self.assertEqual(report['exact_match'],1.0)
 def test_slots_accept_unseen_combinations(self):
  result=parse_with_abstract_patterns(['the','nara','greets','dako','today'],self.model)
  self.assertEqual(result['status'],'accepted')
  self.assertTrue(any(x['slots']=={'1':'nara','3':'dako'} for x in result['matches']))
 def test_unknown_when_no_anchor_pattern(self):
  self.assertEqual(parse_with_abstract_patterns(['never','seen','tokens'],self.model)['status'],'unknown')
 def test_holdout_gold_poison_does_not_change_model(self):
  altered=json.loads(json.dumps(self.data))
  for r in altered['holdout']: r['gold_spans']=[{'start':0,'end':999}]
  m=induce_abstract_patterns(altered,min_support=3,max_window=8,max_slots=2,min_fixed=3)
  self.assertEqual(m['fingerprint'],self.model['fingerprint'])
 def test_model_tampering_rejected(self):
  bad=json.loads(json.dumps(self.model)); bad['patterns'][0]['support']=999
  with self.assertRaises(AbstractPatternError): parse_with_abstract_patterns(['the','a','greets','b','today'],bad)

 def test_model_fingerprint_is_invariant_to_training_row_order(self):
  import random
  fingerprints=set()
  for seed in range(20):
   altered=json.loads(json.dumps(self.data))
   random.Random(seed).shuffle(altered['training'])
   fingerprints.add(induce_abstract_patterns(altered,min_support=3,max_window=8,max_slots=2,min_fixed=3)['fingerprint'])
  self.assertEqual(len(fingerprints),1)

 def test_slot_spans_are_first_class_predictions(self):
  result=parse_with_abstract_patterns(['the','zorp','greets','quill','today'],self.model)
  self.assertEqual(result['decision_status'],'accepted')
  self.assertEqual([(x['start'],x['end']) for x in result['predicted_spans']],[(0,5),(1,2),(3,4)])

 def test_abstraction_prunes_incompatible_specific_subpatterns(self):
  self.assertEqual(len(self.model['patterns']),1)

 def test_partial_coverage_is_conditional_and_reordering_is_unknown(self):
  partial=parse_with_abstract_patterns(['prefix','the','zorp','greets','quill','today','suffix'],self.model)
  reordered=parse_with_abstract_patterns(['the','greets','zorp','quill','today'],self.model)
  self.assertEqual(partial['status'],'conditional')
  self.assertEqual(reordered['status'],'unknown')

 def test_composed_slot_benchmark_unseen_pair(self):
  data=json.loads((ROOT/'examples/structural_discovery/alpha69_composed_slots.json').read_text())
  model=induce_abstract_patterns(data,min_support=3,max_window=8,max_slots=2,min_fixed=3)
  report=evaluate_abstract_patterns(data,model)
  self.assertEqual(report['span_f1'],1.0)
  self.assertEqual(report['exact_match'],1.0)
  self.assertEqual([x['decision_status'] for x in report['cases']],['accepted','accepted'])
  self.assertNotIn(tuple(data['pair_annotations']['holdout_pairs']['ho-unseen-pair']),
                   [tuple(x) for x in data['pair_annotations']['training_pairs']])

 def test_duplicate_ids_rejected(self):
  with self.assertRaises(AbstractPatternError): induce_abstract_patterns({'training':[self.data['training'][0]]*2,'holdout':[]})
 def test_runtime_capability(self):
  wf={'schema_version':1,'name':'abstract-pattern-test','tasks':[{'id':'induce','type':'unsupervised_variable_slot_abstraction','input':{'dataset':self.data,'min_fixed':3}}]}
  with tempfile.TemporaryDirectory() as d:
   r=run_workflow(wf,state_path=Path(d)/'state.json',run_id='alpha68-test')
  self.assertEqual(r['status'],'succeeded')
  self.assertEqual(r['tasks'][0]['output']['evaluation']['exact_match'],1.0)
if __name__=='__main__': unittest.main()
