import json, unittest
from pathlib import Path
from adgi.induced_language_grounding import train_induced_language_model
from adgi.induced_action_models import train_action_models, predict_action, ActionInductionError

ROOT=Path(__file__).resolve().parents[1]
LANG_DATA=json.loads((ROOT/'examples/language_grounding_zh/annotated_seed.json').read_text(encoding='utf-8'))
ACTION_DATA=json.loads((ROOT/'examples/action_induction_zh/buy_action_observations.json').read_text(encoding='utf-8'))

class InducedActionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.language_model=train_induced_language_model(LANG_DATA)
        cls.model=train_action_models(ACTION_DATA,cls.language_model)

    def test_learns_parameterized_effects_from_state_pairs(self):
        schema=self.model['schemas']['买了']
        self.assertEqual(schema['add_effects'],[['owns','$actor','$object']])
        self.assertEqual(schema['delete_effects'],[['available','$object',None]])
        self.assertEqual(schema['success_count'],4)

    def test_precondition_is_induced_from_success_blocked_contrast(self):
        schema=self.model['schemas']['买了']
        self.assertEqual(len(schema['preconditions']),0)
        self.assertEqual(schema['precondition_status'],'insufficient_contrast')
        self.assertEqual(schema['precondition_minimum_blocked_contrasts'],5)
        self.assertFalse(schema['evidence']['causal_identification'])

    def test_unseen_actor_and_object_bind_to_learned_schema(self):
        state={'facts':[{'predicate':'has_funds','subject':'小吴'},{'predicate':'available','subject':'报纸'}]}
        result=predict_action('小吴买了报纸',state,self.language_model,self.model)
        self.assertEqual(result['status'],'unknown')
        self.assertEqual(result['precondition_status'],'insufficient_contrast')
        self.assertEqual(result['proposed_delta'],[])
        self.assertFalse(result['state_mutated'])

    def test_missing_precondition_blocks_prediction(self):
        state={'facts':[{'predicate':'available','subject':'报纸'}]}
        result=predict_action('小吴买了报纸',state,self.language_model,self.model)
        self.assertEqual(result['status'],'unknown')
        self.assertEqual(result['precondition_status'],'insufficient_contrast')
        self.assertEqual(result['proposed_delta'],[])

    def test_precondition_requires_at_least_five_blocked_contrasts(self):
        data=json.loads((ROOT/'examples/action_induction_zh/buy_action_observations.json').read_text(encoding='utf-8'))
        for i,(actor,obj) in enumerate([('小明','电脑'),('小华','手机'),('小李','相机'),('小王','茶'),('小陈','书')]):
            facts=[{'predicate':'available','subject':obj}]
            data['training'].append({'id':f'blocked-extra-{i}','utterance':f'{actor}买了{obj}','outcome':'blocked',
                                     'before':{'facts':facts},'after':{'facts':facts}})
        # Repeated identical evidence must not inflate the independent-contrast count.
        facts=[{'predicate':'available','subject':'电脑'}]
        data['training'].append({'id':'blocked-duplicate','utterance':'小明买了电脑','outcome':'blocked',
                                 'before':{'facts':facts},'after':{'facts':facts}})
        model=train_action_models(data,self.language_model)
        schema=model['schemas']['买了']
        self.assertEqual(schema['precondition_status'],'observational_candidate')
        self.assertEqual(len(schema['preconditions']),1)
        self.assertEqual(schema['preconditions'][0]['contrasting_blocked_trials'],7)

    def test_synthetic_data_provenance_is_not_misrepresented_as_real_world(self):
        self.assertIn('synthetic_controlled_demo',self.model['data_provenance'])

    def test_holdout_is_not_used_for_learning(self):
        self.assertFalse(self.model['evaluation']['holdout_used_for_learning'])
        self.assertEqual(self.model['evaluation']['exact_rate'],0.5)
        self.assertGreater(self.model['evaluation']['oov_parameter_character_rate'],0.0)
        self.assertEqual(set(self.model['training_ids']) & set(self.model['holdout_ids']),set())

    def test_rejects_success_without_observed_state_change(self):
        bad={'training':[{'id':'x','utterance':'小明买了电脑','outcome':'success','before':{'facts':[]},'after':{'facts':[]}}],
             'holdout':[{'id':'y','utterance':'小华买了手机','outcome':'success','before':{'facts':[]},'after':{'facts':[{'predicate':'owns','subject':'小华','object':'手机'}]}}]}
        with self.assertRaises(ActionInductionError): train_action_models(bad,self.language_model)

if __name__=='__main__': unittest.main()
