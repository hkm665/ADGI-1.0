import json, unittest
from pathlib import Path
from adgi.induced_language_grounding import train_induced_language_model, interpret_with_induced_model

ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'examples/language_grounding_zh/syntax_transfer_benchmark.json').read_text(encoding='utf-8'))

class SyntaxTransferBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model=train_induced_language_model(DATA,epochs=30)
    def test_six_construction_families_are_reported_separately(self):
        report=self.model['evaluation']['by_construction']
        self.assertEqual(set(report),{'adjunct','ba','bei','result_complement','double_object','serial'})
        self.assertTrue(all(x['examples']==2 for x in report.values()))
    def test_training_and_holdout_ids_are_disjoint(self):
        self.assertFalse(set(self.model['training_ids']) & set(self.model['holdout_ids']))
    def test_recipient_role_is_supported(self):
        self.assertIn('B-RECIPIENT', self.model['weights'].get('bias',{}))
    def test_margin_is_not_reported_as_probability(self):
        result=interpret_with_induced_model('小林周末在超市买了茶',self.model)
        self.assertIn(result['status'],{'conditional','ambiguous','unknown'})
        self.assertEqual(result['confidence']['kind'],'uncalibrated_sequence_margin')
        self.assertIsNone(result['confidence']['probability'])
    def test_no_state_mutation(self):
        result=interpret_with_induced_model('电脑被小明买走了',self.model)
        self.assertFalse(result['state_mutated'])

if __name__=='__main__': unittest.main()
