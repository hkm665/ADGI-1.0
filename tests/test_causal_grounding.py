import copy, json, unittest
from pathlib import Path
from adgi.causal_grounding import CausalGroundingError, learn_interventional_grounding

class InterventionalGroundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/'examples'/'causal'/'factorial_grounding_seed.json'
        cls.data=json.loads(p.read_text(encoding='utf-8'))

    def test_recovers_main_effects_and_interaction(self):
        r=learn_interventional_grounding(self.data)
        effects={x['term']:x['coefficient'] for x in r['training']['models']['signal']['effects']}
        self.assertAlmostEqual(effects['luma'],2.0)
        self.assertAlmostEqual(effects['nori'],3.0)
        self.assertAlmostEqual(effects['luma × nori'],4.0)

    def test_control_condition_is_retained_as_intercept(self):
        r=learn_interventional_grounding(self.data)
        effects={x['term']:x['coefficient'] for x in r['training']['models']['signal']['effects']}
        self.assertAlmostEqual(effects['baseline'],0.0)

    def test_generalizes_to_unseen_experiment_block(self):
        r=learn_interventional_grounding(self.data)
        self.assertEqual(r['holdout']['block_count'],1)
        self.assertAlmostEqual(r['holdout']['outcomes']['signal']['rmse'],0.0)

    def test_holdout_is_not_used_for_fit(self):
        r=learn_interventional_grounding(self.data)
        self.assertFalse(r['training']['holdout_used_for_fit'])
        self.assertEqual(r['training']['block_count'],2)

    def test_reports_conditional_not_verified_causal_status(self):
        r=learn_interventional_grounding(self.data)
        self.assertEqual(r['status'],'conditional_causal_candidate')
        self.assertTrue(any('not independently audited' in x for x in r['causal_assumptions']))

    def test_rejects_missing_randomization_protocol(self):
        d=copy.deepcopy(self.data); d.pop('assignment_protocol')
        with self.assertRaises(CausalGroundingError): learn_interventional_grounding(d)

    def test_rejects_unrandomized_trial(self):
        d=copy.deepcopy(self.data); d['training'][0]['randomized']=False
        with self.assertRaises(CausalGroundingError): learn_interventional_grounding(d)

    def test_rejects_incomplete_factorial_block(self):
        d=copy.deepcopy(self.data); d['training'].pop()
        with self.assertRaises(CausalGroundingError): learn_interventional_grounding(d)

    def test_rejects_train_holdout_block_leakage(self):
        d=copy.deepcopy(self.data); d['holdout'][0]['block']='train-A'
        with self.assertRaises(CausalGroundingError): learn_interventional_grounding(d)

    def test_rejects_unseen_holdout_token(self):
        d=copy.deepcopy(self.data); d['holdout'][0]['utterance']='mira'
        with self.assertRaises(CausalGroundingError): learn_interventional_grounding(d)

    def test_rejects_non_numeric_outcome(self):
        d=copy.deepcopy(self.data); d['training'][0]['after']['signal']='high'
        with self.assertRaises(CausalGroundingError): learn_interventional_grounding(d)

    def test_rejects_duplicate_trial_ids(self):
        d=copy.deepcopy(self.data); d['training'][1]['id']=d['training'][0]['id']
        with self.assertRaises(CausalGroundingError): learn_interventional_grounding(d)

    def test_supports_multiple_outcome_variables(self):
        d=copy.deepcopy(self.data)
        for part in ('training','holdout'):
            for row in d[part]:
                delta=row['after']['signal']-row['before']['signal']
                row['before']['count']=5
                row['after']['count']=5+2*delta
        r=learn_interventional_grounding(d)
        self.assertIn('count',r['training']['models'])
        self.assertAlmostEqual(r['holdout']['outcomes']['count']['rmse'],0.0)

    def test_pairwise_model_is_explicitly_bounded(self):
        r=learn_interventional_grounding(self.data)
        self.assertEqual(r['method'],'balanced factorial contrasts via least-squares main and pairwise interaction model')
        self.assertTrue(any('higher-order' in x for x in r['causal_assumptions']))

if __name__=='__main__': unittest.main()
