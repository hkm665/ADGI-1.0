import json
import unittest
from pathlib import Path
from adgi.semantic_composition import (
    SemanticCompositionError, evaluate_binary_connective,
    induce_binary_connective, interpret_composition,
)


class SemanticCompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'examples' / 'semantic_composition_seed.json'
        cls.data = json.loads(path.read_text(encoding='utf-8'))

    def test_induces_opaque_conditional_truth_table(self):
        model = induce_binary_connective(self.data)
        self.assertEqual(model['status'], 'connective_induced')
        self.assertEqual(model['connective']['marker'], 'za')
        table = {(x['left'], x['right']): x['result'] for x in model['connective']['truth_table']}
        self.assertEqual(table, {(False, False): True, (False, True): True,
                                 (True, False): False, (True, True): True})

    def test_asymmetric_truth_table_captures_direction(self):
        model = induce_binary_connective(self.data)
        forward = interpret_composition('ka dax mi za su lom ka', model, True, False)
        reverse = interpret_composition('su lom ka za ka dax mi', model, False, True)
        self.assertFalse(forward['result_truth'])
        self.assertTrue(reverse['result_truth'])

    def test_generalizes_to_unseen_clause_pairs(self):
        report = evaluate_binary_connective(self.data)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['holdout']['accuracy'], 1.0)

    def test_unknown_connective_is_not_guessed(self):
        model = induce_binary_connective(self.data)
        result = interpret_composition('ka dax mi xx su lom ka', model, True, False)
        self.assertEqual(result['status'], 'unknown')

    def test_unknown_component_truth_is_not_guessed(self):
        model = induce_binary_connective(self.data)
        result = interpret_composition('ka dax mi za su lom ka', model, True, None)
        self.assertEqual(result['status'], 'unknown')

    def test_incomplete_truth_table_does_not_induce(self):
        data = json.loads(json.dumps(self.data))
        data['training'].pop()
        model = induce_binary_connective(data)
        self.assertNotEqual(model['status'], 'connective_induced')

    def test_conflicting_truth_table_does_not_induce(self):
        data = json.loads(json.dumps(self.data))
        row = dict(data['training'][0]); row['result_truth'] = False
        data['training'].append(row)
        model = induce_binary_connective(data)
        self.assertNotEqual(model['status'], 'connective_induced')

    def test_bad_training_annotation_rejected(self):
        data = json.loads(json.dumps(self.data))
        data['training'][0]['left_truth'] = 'true'
        with self.assertRaises(SemanticCompositionError):
            induce_binary_connective(data)

    def test_unknown_clause_token_is_not_guessed(self):
        model = induce_binary_connective(self.data)
        result = interpret_composition('ka dax blorp za su lom ka', model, True, False)
        self.assertEqual(result['status'], 'unknown')

    def test_holdout_required(self):
        data = json.loads(json.dumps(self.data)); data['holdout'] = []
        with self.assertRaises(SemanticCompositionError):
            evaluate_binary_connective(data)


if __name__ == '__main__':
    unittest.main()
