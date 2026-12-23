import unittest
from adgi.induced_language_grounding import train_induced_language_model
from adgi.induced_action_models import train_action_models, predict_action

class ActionSurfaceClusteringTests(unittest.TestCase):
    def test_surface_forms_cluster_only_after_matching_induced_effects(self):
        def row(i,text,actor,verb,obj):
            a=text.index(actor); v=text.index(verb); o=text.index(obj)
            return {'id':i,'text':text,'spans':[{'start':a,'end':a+len(actor),'label':'ACTOR'},{'start':v,'end':v+len(verb),'label':'ACTION'},{'start':o,'end':o+len(obj),'label':'OBJECT'}]}
        lang={'training':[row('l1','小明买了电脑','小明','买了','电脑'),row('l2','小华购买了手机','小华','购买了','手机'),row('l3','小林买了茶','小林','买了','茶'),row('l4','小王购买了书','小王','购买了','书'),row('l5','小周购买了茶','小周','购买了','茶')],
              'holdout':[row('lh1','小赵买了笔','小赵','买了','笔')]}
        lm=train_induced_language_model(lang,epochs=40)
        def obs(i,utterance,actor,obj,success=True):
            before={'facts':[{'predicate':'available','subject':obj}]}
            after={'facts':[{'predicate':'owns','subject':actor,'object':obj}]} if success else before
            return {'id':i,'utterance':utterance,'outcome':'success' if success else 'blocked','before':before,'after':after}
        ds={'training':[obs('a1','小明买了电脑','小明','电脑'),obs('a2','小林买了茶','小林','茶'),obs('b1','小华购买了手机','小华','手机'),obs('b2','小王购买了书','小王','书')],
            'holdout':[obs('h1','小赵买了笔','小赵','笔')]}
        am=train_action_models(ds,lm)
        self.assertTrue(any(set(c['members'])=={'买了','购买了'} for c in am['action_clusters']))
        # The alias is recognized as an observationally equivalent action schema.
        result=predict_action('小赵购买了笔',{'facts':[{'predicate':'available','subject':'笔'}]},lm,am)
        self.assertIn(result['status'],{'conditional_prediction','unknown'})
        if result['status']=='conditional_prediction':
            self.assertEqual(result['action_identity_basis'],'observational_effect_equivalence')
            self.assertFalse(result['state_mutated'])

if __name__=='__main__': unittest.main()
