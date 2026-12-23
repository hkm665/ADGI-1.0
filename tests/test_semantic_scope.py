import json
import unittest
from pathlib import Path
from adgi.semantic_scope import SemanticScopeError, evaluate_semantic_scope, _Parser

class SemanticScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/'examples'/'semantic_scope_seed.json'
        cls.data=json.loads(p.read_text(encoding='utf-8'))
    def test_induced_markers_are_reused(self):
        r=evaluate_semantic_scope(self.data)
        self.assertEqual(r['status'],'passed')
        self.assertEqual(r['induced_markers'],{'negation':'nu','binary':'za'})
    def test_nested_scope_holdout(self):
        r=evaluate_semantic_scope(self.data)
        self.assertEqual(r['holdout']['passed'],8)
    def test_scope_distinguishes_grouping(self):
        r=evaluate_semantic_scope(self.data)
        a,b=r['holdout']['cases'][2:4]
        self.assertNotEqual(a['actual']['truth'],b['actual']['truth'])
    def test_negation_of_whole_expression_differs_from_inner_negation(self):
        r=evaluate_semantic_scope(self.data)
        a,b=r['holdout']['cases'][4:6]
        self.assertNotEqual(a['actual']['truth'],b['actual']['truth'])
    def test_ast_preserves_nested_left_and_right_scope(self):
        r=evaluate_semantic_scope(self.data)
        tree=r['holdout']['cases'][2]['actual']['tree']
        self.assertEqual(tree['kind'],'binary')
        self.assertEqual(tree['right']['kind'],'binary')
    def test_unknown_atom_not_guessed(self):
        r=evaluate_semantic_scope(self.data)
        self.assertEqual(r['holdout']['cases'][7]['actual']['status'],'unknown')
    def test_malformed_parentheses_not_guessed(self):
        r=evaluate_semantic_scope(self.data)
        self.assertEqual(r['holdout']['cases'][6]['actual']['status'],'unknown')
    def test_unknown_truth_value_rejected_as_unknown(self):
        d=json.loads(json.dumps(self.data)); d['holdout'][0]['atom_truths'].pop('p')
        r=evaluate_semantic_scope(d)
        self.assertEqual(r['holdout']['cases'][0]['actual']['status'],'unknown')
    def test_unknown_operator_not_accepted(self):
        d=json.loads(json.dumps(self.data)); d['holdout'][0]['expression']='( p xx q )'
        r=evaluate_semantic_scope(d)
        self.assertEqual(r['holdout']['cases'][0]['actual']['status'],'unknown')
    def test_non_boolean_expected_truth_rejected(self):
        d=json.loads(json.dumps(self.data)); d['training'][0]['expected_truth']='false'
        with self.assertRaises(SemanticScopeError): evaluate_semantic_scope(d)
    def test_duplicate_atoms_rejected(self):
        d=json.loads(json.dumps(self.data)); d['atoms']=['p','p']
        with self.assertRaises(SemanticScopeError): evaluate_semantic_scope(d)
    def test_empty_holdout_fails(self):
        d=json.loads(json.dumps(self.data)); d['holdout']=[]
        self.assertEqual(evaluate_semantic_scope(d)['status'],'failed')

if __name__=='__main__': unittest.main()
