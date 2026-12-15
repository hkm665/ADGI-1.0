import json, unittest
from pathlib import Path
from adgi.grounded_learning import GroundingError, learn_grounded_events, propose_discriminating_probe, update_with_feedback

class GroundedLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/'examples'/'grounded_event_learning_seed.json'
        cls.data=json.loads(p.read_text(encoding='utf-8'))
    def test_learns_token_effect_associations_without_semantic_labels(self):
        r=learn_grounded_events(self.data)
        self.assertIn('luma',r['training']['model']['token_effects'])
        self.assertIn('lamp:off->on',[x['effect'] for x in r['training']['model']['token_effects']['luma']])
    def test_holdout_compositional_transfer(self):
        r=learn_grounded_events(self.data)
        self.assertEqual(r['holdout']['accuracy'],1.0)
    def test_unknown_token_is_not_guessed(self):
        r=learn_grounded_events(self.data)
        self.assertEqual(r['holdout']['cases'][3]['predicted'],[])
    def test_holdout_never_used_for_learning(self):
        r=learn_grounded_events(self.data)
        self.assertFalse(r['training']['holdout_used_for_learning'])
    def test_training_effects_require_contrastive_support(self):
        d=json.loads(json.dumps(self.data)); d['min_support']=3
        r=learn_grounded_events(d)
        self.assertEqual(r['training']['model']['token_effects'],{})
    def test_ambiguity_not_overclaimed_when_two_tokens_share_effect(self):
        d=json.loads(json.dumps(self.data)); d['training'] += [dict(d['training'][0],id='tr-5',utterance='mira dax'),dict(d['training'][1],id='tr-6',utterance='mira wug')]
        r=learn_grounded_events(d)
        self.assertIn('mira',r['training']['model']['token_effects'])
        self.assertIn('luma',r['training']['model']['token_effects'])
    def test_active_probe_selects_disagreement(self):
        models=[{'token_effects':{'luma':['lamp:off->on']}},{'token_effects':{'luma':['lamp:off->off']}}]
        r=propose_discriminating_probe(models,['luma','nori'],{'luma':1,'nori':2})
        self.assertEqual(r['selected']['utterance'],'luma')
        self.assertEqual(r['status'],'probe_proposed')
    def test_no_discriminating_probe_reported(self):
        models=[{'token_effects':{'x':['a']}},{'token_effects':{'x':['a']}}]
        self.assertEqual(propose_discriminating_probe(models,['x'])['status'],'no_discriminating_probe')
    def test_feedback_refits_model_without_moving_holdout(self):
        feedback=[{'id':'fb-1','utterance':'sela dax','before':{'lamp':'off','door':'closed'},'after':{'lamp':'on','door':'closed'}},
                  {'id':'fb-2','utterance':'sela wug','before':{'lamp':'off','door':'closed'},'after':{'lamp':'on','door':'closed'}}]
        r=update_with_feedback(self.data,feedback)
        self.assertTrue(r['holdout_partition_unchanged'])
        self.assertEqual(r['training_examples_after'],6)
        self.assertIn('sela',r['updated_model']['token_effects'])
    def test_invalid_states_rejected(self):
        d=json.loads(json.dumps(self.data)); d['training'][0]['after'].pop('door')
        with self.assertRaises(GroundingError): learn_grounded_events(d)
    def test_empty_holdout_rejected(self):
        d=json.loads(json.dumps(self.data)); d['holdout']=[]
        with self.assertRaises(GroundingError): learn_grounded_events(d)
    def test_threshold_validation(self):
        d=json.loads(json.dumps(self.data)); d['association_threshold']=0
        with self.assertRaises(GroundingError): learn_grounded_events(d)
    def test_same_interface_transfers_to_a_different_state_domain(self):
        d={"min_support":2,"association_threshold":0.5,
           "training":[
             {"utterance":"kepa r","before":{"motor":"idle"},"after":{"motor":"running"}},
             {"utterance":"kepa s","before":{"motor":"idle"},"after":{"motor":"running"}},
             {"utterance":"tova r","before":{"motor":"idle"},"after":{"motor":"stopped"}},
             {"utterance":"tova s","before":{"motor":"idle"},"after":{"motor":"stopped"}}],
           "holdout":[{"utterance":"kepa unseen","before":{"motor":"idle"},"after":{"motor":"running"}}]}
        r=learn_grounded_events(d)
        self.assertEqual(r['holdout']['accuracy'],1.0)
        self.assertIn('motor:idle->running',r['holdout']['cases'][0]['predicted'])
    def test_noisy_example_does_not_create_universal_claim(self):
        d=json.loads(json.dumps(self.data))
        d['training'].append({"id":"noise","utterance":"luma dax","before":{"lamp":"off","door":"closed"},"after":{"lamp":"off","door":"closed"}})
        r=learn_grounded_events(d)
        self.assertLess(r['training']['model']['token_effects']['luma'][0]['confidence'],1.0)
        self.assertEqual(r['holdout']['accuracy'],1.0)

if __name__=='__main__': unittest.main()
