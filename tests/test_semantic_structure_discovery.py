import json
import unittest
from pathlib import Path
from adgi.semantic_structure_discovery import StructureDiscoveryError, discover_unparenthesized_structure, _parse_forest

class SemanticStructureDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/'examples'/'semantic_structure_discovery_seed.json'
        cls.data=json.loads(p.read_text(encoding='utf-8'))
    def test_end_to_end_discovers_unparenthesized_structure(self):
        r=discover_unparenthesized_structure(self.data)
        self.assertEqual(r['status'],'passed')
        self.assertEqual(r['training']['uniquely_resolved'],1)
    def test_holdout_transfers_to_unseen_atoms(self):
        r=discover_unparenthesized_structure(self.data)
        self.assertEqual(r['holdout']['passed'],4)
    def test_no_parentheses_are_supplied(self):
        self.assertNotIn('(',self.data['training'][0]['expression'])
        self.assertNotIn(')',self.data['training'][0]['expression'])
    def test_all_binary_parenthesizations_generated(self):
        trees=_parse_forest('p za q za r za s',set('pqrs'),'nu','za')
        self.assertEqual(len(trees),5)
    def test_underdetermined_structure_remains_ambiguous(self):
        r=discover_unparenthesized_structure(self.data)
        self.assertEqual(r['holdout']['cases'][1]['actual']['status'],'ambiguous_structure')
        self.assertGreater(r['holdout']['cases'][1]['actual']['candidate_count'],1)
    def test_unknown_token_is_not_guessed(self):
        r=discover_unparenthesized_structure(self.data)
        self.assertEqual(r['holdout']['cases'][2]['actual']['status'],'unknown')
    def test_malformed_expression_is_unknown(self):
        r=discover_unparenthesized_structure(self.data)
        self.assertEqual(r['holdout']['cases'][3]['actual']['status'],'unknown')
    def test_missing_truth_observation_does_not_create_candidate(self):
        d=json.loads(json.dumps(self.data)); d['training'][0]['observations'][0]['atom_truths'].pop('p')
        r=discover_unparenthesized_structure(d)
        self.assertEqual(r['training']['cases'][0]['status'],'no_consistent_structure')
    def test_unknown_operator_training_does_not_induce(self):
        d=json.loads(json.dumps(self.data)); d['connective_training']['training']=[dict(x, utterance=x['utterance'].replace(' za ',' xx ')) for x in d['connective_training']['training']]; d['training'][0]['expression']='p xx q xx r'
        r=discover_unparenthesized_structure(d)
        self.assertNotEqual(r['status'],'passed')
    def test_search_limit_is_explicit(self):
        with self.assertRaises(StructureDiscoveryError):
            _parse_forest(' '.join(['p','za','q','za','r','za','s','za','p','za','q','za','r','za','s','za','p']),set('pqrs'),'nu','za')
    def test_non_boolean_observation_rejected(self):
        d=json.loads(json.dumps(self.data)); d['training'][0]['observations'][0]['result']='true'
        with self.assertRaises(StructureDiscoveryError): discover_unparenthesized_structure(d)
    def test_empty_holdout_fails(self):
        d=json.loads(json.dumps(self.data)); d['holdout']=[]
        self.assertEqual(discover_unparenthesized_structure(d)['status'],'failed')

if __name__=='__main__': unittest.main()
