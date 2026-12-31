import json, unittest
from collections import defaultdict
from pathlib import Path
from adgi.induced_language_grounding import train_induced_language_model, interpret_with_induced_model, annotation_learning_curve, evaluate_structural_probe, InductionError

ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'examples/language_grounding_zh/annotated_seed.json').read_text(encoding='utf-8'))

class InducedLanguageGroundingTests(unittest.TestCase):

    def test_extended_features_mark_cjk_characters(self):
        from adgi.induced_language_grounding import _features_for
        features = _features_for(["中", "A"], 0, "O", "extended")
        self.assertIn("is_cjk=1", features)
        latin_features = _features_for(["A"], 0, "O", "extended")
        self.assertIn("is_cjk=0", latin_features)

    @classmethod
    def setUpClass(cls): cls.model=train_induced_language_model(DATA)

    def test_adverbial_is_not_actor_on_heldout(self):
        out=interpret_with_induced_model('小林昨天在药店买了药品',self.model)
        roles={(x['label'],x['text']) for x in out['spans']}
        self.assertIn(('ACTOR','小林'),roles)
        self.assertIn(('ADJUNCT','昨天在药店'),roles)
        self.assertNotIn(('ACTOR','小林昨天在药店'),roles)

    def test_negation_is_clause_local_and_preserves_positive_clause(self):
        out=interpret_with_induced_model('小吴买了报纸，而且没有买杂志',self.model)
        self.assertEqual(len(out['clauses']),2)
        self.assertFalse(out['clauses'][0]['negated'])
        self.assertTrue(out['clauses'][1]['negated'])
        self.assertEqual(out['clauses'][0]['objects'],['报纸'])
        self.assertEqual(out['clauses'][1]['objects'],['杂志'])
        self.assertEqual(out['state_delta'],[])
        self.assertFalse(out['state_mutated'])

    def test_unknown_ba_sentence_abstains_instead_of_swapping_roles(self):
        out=interpret_with_induced_model('小红把书送给了小明',self.model)
        self.assertEqual(out['status'],'unknown')
        self.assertEqual(out['spans'],[])
        self.assertEqual(out['state_delta'],[])

    def test_unknown_resultative_sentence_abstains_instead_of_inventing_object(self):
        out=interpret_with_induced_model('他把那台用了五年的旧车卖掉了',self.model)
        self.assertEqual(out['status'],'unknown')
        self.assertEqual(out['spans'],[])
        self.assertEqual(out['state_delta'],[])

    def test_holdout_reports_oov_separately_and_is_disjoint(self):
        e=self.model['evaluation']
        self.assertFalse(e['holdout_used_for_learning'])
        self.assertGreater(e['oov_gold_span_count'],0)
        self.assertIsNotNone(e['oov_span_f1'])
        self.assertFalse(set(self.model['training_ids']) & set(self.model['holdout_ids']))

    def test_interpretation_exposes_raw_path_and_negation_diagnostics(self):
        out=interpret_with_induced_model('小吴买了报纸，而且没有买杂志',self.model)
        diag=out['diagnostics']
        self.assertIn('all_o_path_score',diag)
        self.assertIn('best_minus_all_o_score',diag)
        self.assertIn('top_paths',diag)
        self.assertEqual(diag['score_semantics'].split(';')[0],'raw uncalibrated perceptron path scores')

    def test_structural_probe_is_scored_without_training(self):
        probe={'note':'flat spans only','items':[{'id':'p1','text':'小林买书','structure':'simple','spans':[
            {'start':0,'end':2,'label':'ACTOR'},{'start':2,'end':3,'label':'ACTION'},
            {'start':3,'end':4,'label':'OBJECT'}]}]}
        result=evaluate_structural_probe(self.model,probe)
        self.assertEqual(result['probe_examples'],1)
        self.assertFalse(result['training_performed'])
        self.assertIn('not an untouched final test',result['limitations'][2])

    def test_fixed_oov_reference_inventory_prevents_subset_leakage(self):
        data={'training':[{'id':'t1','text':'甲买乙','spans':[],'skeleton_id':'TRAIN-A'}],
              'holdout':[{'id':'h1','text':'丙卖丁','spans':[],'skeleton_id':'OMITTED-TRAIN-B'}],
              'fixed_oov_ids':['h1'],
              'fixed_oov_reference_skeleton_ids':['TRAIN-A','OMITTED-TRAIN-B']}
        with self.assertRaisesRegex(InductionError,'complete training pool'):
            train_induced_language_model(data,epochs=1)

    def test_nbest_top_path_matches_single_best_decoder(self):
        from adgi.induced_language_grounding import _decode, _decode_nbest
        paths=_decode_nbest("小吴买了报纸",self.model["weights"],k=2,feature_profile=self.model.get("feature_profile","base"))
        self.assertTrue(paths)
        self.assertEqual(paths[0][1],_decode("小吴买了报纸",self.model["weights"],self.model.get("feature_profile","base")))

    def test_structured_update_uses_gold_and_predicted_histories_separately(self):
        from adgi.induced_language_grounding import _update
        weights=defaultdict(lambda:defaultdict(float)); totals=defaultdict(lambda:defaultdict(float)); stamps=defaultdict(lambda:defaultdict(int))
        _update(weights,totals,stamps,1,list("甲乙"),["B-ACTOR","I-ACTOR"],["O","B-ACTOR"])
        self.assertEqual(weights["__TRANS__"]["B-ACTOR=>I-ACTOR"],1.0)
        self.assertEqual(weights["prev=B-ACTOR"]["I-ACTOR"],1.0)
        self.assertEqual(weights["prev=O"]["B-ACTOR"],0.0)

    def test_duplicate_example_ids_are_rejected(self):
        data={"training":[{"id":"same","text":"甲买乙","spans":[]},
                           {"id":"same","text":"丙卖丁","spans":[]}],"holdout":[{"id":"h","text":"戊买己","spans":[]}]}
        with self.assertRaisesRegex(InductionError,"IDs must be unique"):
            train_induced_language_model(data,epochs=1)

    def test_feature_profiles_have_exact_declared_dimensions(self):
        from adgi.induced_language_grounding import _features_for
        chars=list('甲乙丙')
        self.assertEqual(len(_features_for(chars,1,'O','base')),12)
        self.assertEqual(len(_features_for(chars,1,'O','extended')),30)

    def test_fixed_oov_unique_skeleton_minimum_is_enforced(self):
        data={'training':[{'id':'t1','text':'甲买乙','spans':[],'skeleton_id':'T'}],
              'holdout':[{'id':'h1','text':'丙卖丁','spans':[],'skeleton_id':'H1'},
                         {'id':'h2','text':'戊卖己','spans':[],'skeleton_id':'H1'}],
              'fixed_oov_ids':['h1','h2'],'min_fixed_oov_unique_skeletons':2}
        with self.assertRaisesRegex(InductionError,'unique skeletons'):
            train_induced_language_model(data,epochs=1)

    def test_learning_curve_keeps_holdout_fixed_and_does_not_fake_per_1000_slope(self):
        out=annotation_learning_curve(DATA,repeats=2,epochs=2)
        self.assertEqual(out['fixed_holdout_ids'],self.model['holdout_ids'])
        self.assertIsNone(out['f1_gain_per_1000_annotations'])
        self.assertGreater(len(out['curve']),1)

if __name__=='__main__': unittest.main()
