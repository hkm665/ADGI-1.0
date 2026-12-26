import unittest
from adgi.discovery import discover, discover_piecewise, DiscoveryError

class DiscoveryTests(unittest.TestCase):
    def test_square_and_cube_examples(self):
        import json
        from pathlib import Path
        for name,feature,coefficient in [('A_square','(s)^2','6'),('B_cube','(s)^3','1')]:
            d=json.loads(Path(f'examples/discovery/{name}.json').read_text())
            r=discover(d,max_features=2)
            self.assertTrue(any(m['coefficients'].get(feature)==coefficient for m in r['results']),name)

    def test_discovers_off_grid_rational_slope(self):
        d={'variables':['x'],'observations':[{'id':str(x),'state':{'x':x},'value':str(__import__('fractions').Fraction(3*x,100)),'source':'s'} for x in (1,2,3,4)]}
        r=discover(d,max_features=1)
        self.assertEqual(r['status'],'discovery_found')
        self.assertTrue(any(m['coefficients'].get('x')=='3/100' for m in r['results']))
    def test_decimals_are_exact_decimal_rationals(self):
        d={'variables':['x'],'observations':[{'id':'a','state':{'x':'0.0'},'value':'12.4','source':'s'},{'id':'b','state':{'x':'1.0'},'value':'12.437','source':'s'},{'id':'c','state':{'x':'2.0'},'value':'12.474','source':'s'}]}
        r=discover(d,max_features=1)
        self.assertTrue(any(m['coefficients'].get('x')=='37/1000' and m['coefficients'].get('1')=='62/5' for m in r['results']))
    def test_underdetermined_not_promoted(self):
        d={'variables':['x'],'observations':[{'id':'a','state':{'x':1},'value':2,'source':'s'},{'id':'b','state':{'x':2},'value':4,'source':'s'}]}
        r=discover(d,max_features=1)
        self.assertNotEqual(r['status'],'discovery_found')
        self.assertTrue(r['non_identifiable'])
    def test_holdout_failure_excludes_candidate(self):
        d={'variables':['x'],'holdout_ids':['h'],'observations':[{'id':'a','state':{'x':1},'value':3,'source':'s'},{'id':'b','state':{'x':2},'value':6,'source':'s'},{'id':'c','state':{'x':3},'value':9,'source':'s'},{'id':'h','state':{'x':4},'value':13,'source':'h'}]}
        r=discover(d,max_features=1)
        self.assertNotEqual(r['status'],'discovery_found')
    def test_generates_reciprocal_squared_feature(self):
        d={'variables':['r'],'observations':[{'id':str(x),'state':{'r':x},'value':str(__import__('fractions').Fraction(12,x*x)),'source':'s'} for x in (1,2,3,4)]}
        r=discover(d,max_features=1)
        self.assertTrue(any('1/(r)^2' in m['features'] for m in r['results']))
    def test_piecewise_dp_finds_three_segments(self):
        xs=[1,2,3,4,6,7,12,13]
        ys=[3*x for x in xs[:4]]+[5*x-10 for x in xs[4:6]]+[8*x-40 for x in xs[6:]]
        d={'variables':['x'],'observations':[{'id':str(x),'state':{'x':x},'value':y,'source':'s'} for x,y in zip(xs,ys)]}
        r=discover_piecewise(d,'x')
        self.assertEqual(r['segment_count'],3)
        self.assertEqual([x['slope'] for x in r['segments']],['3','5','8'])
    def test_piecewise_two_point_segments_warn(self):
        d={'variables':['x'],'observations':[{'id':str(x),'state':{'x':x},'value':y,'source':'s'} for x,y in [(1,3),(2,6),(4,10),(5,15)]]}
        r=discover_piecewise(d,'x')
        self.assertTrue(all(x['identifiability'] in ('two_point_only_no_internal_redundancy','overdetermined_within_segment') for x in r['segments']))
    def test_generates_three_variable_product_ratio(self):
        d={'variables':['a','b','c'],'observations':[
            {'id':'1','state':{'a':1,'b':2,'c':1},'value':2,'source':'s'},
            {'id':'2','state':{'a':2,'b':3,'c':1},'value':6,'source':'s'},
            {'id':'3','state':{'a':3,'b':4,'c':2},'value':6,'source':'s'},
            {'id':'4','state':{'a':4,'b':5,'c':2},'value':10,'source':'s'},
            {'id':'5','state':{'a':5,'b':6,'c':1},'value':30,'source':'s'}]}
        r=discover(d,max_features=1,max_candidates=3000)
        self.assertTrue(any('(a)*(b)/(c)' in m['features'] for m in r['results']))

    def test_piecewise_holdout_is_not_used_for_breakpoint_search(self):
        xs=[1,2,3,4,6,7,12,13]
        ys=[3*x for x in xs[:4]]+[5*x-10 for x in xs[4:6]]+[8*x-40 for x in xs[6:]]
        rows=[{'id':str(x),'state':{'x':x},'value':y,'source':'train'} for x,y in zip(xs,ys)]
        rows.append({'id':'h','state':{'x':14},'value':999,'source':'holdout'})
        r=discover_piecewise({'variables':['x'],'holdout_ids':['h'],'observations':rows},'x')
        self.assertEqual(r['segment_count'],3)
        self.assertFalse(r['holdout_pass'])

    def test_decimal_circle_does_not_claim_pi(self):
        from pathlib import Path
        import json
        d=json.loads(Path('examples/discovery/C_circle_decimal.json').read_text())
        r=discover(d,max_features=2)
        coeffs=[m['coefficients'].get('(r)^2') for m in r['results']]
        self.assertIn('3927/1250',coeffs)
        self.assertNotIn('pi',str(r).lower())

    def test_candidate_limit_counts_only_evaluated_subsets(self):
        d = {
            'variables': ['x'],
            'observations': [
                {'id': 'a', 'state': {'x': 0}, 'value': 1, 'source': 'train'},
                {'id': 'b', 'state': {'x': 1}, 'value': 3, 'source': 'train'},
                {'id': 'c', 'state': {'x': 2}, 'value': 5, 'source': 'train'},
                {'id': 'd', 'state': {'x': 3}, 'value': 7, 'source': 'train'},
            ],
        }
        limited = discover(d, max_features=1, max_candidates=1, max_depth=1)
        self.assertEqual(limited['candidate_count'], 1)
        self.assertGreater(limited['candidate_space_size'], limited['candidate_count'])
        self.assertTrue(limited['candidate_limit_reached'])
        self.assertFalse(limited['search_complete'])

        complete = discover(d, max_features=1, max_candidates=100, max_depth=1)
        self.assertEqual(complete['candidate_count'], complete['candidate_space_size'])
        self.assertFalse(complete['candidate_limit_reached'])
        self.assertTrue(complete['search_complete'])

    def test_noisy_candidate_limit_counts_only_evaluated_subsets(self):
        from adgi.discovery import discover_noisy
        data = {'variables': ['x'], 'observations': [
            {'id': 'a', 'state': {'x': 0}, 'value': 1, 'source': 'train'},
            {'id': 'b', 'state': {'x': 1}, 'value': 3, 'source': 'train'},
            {'id': 'c', 'state': {'x': 2}, 'value': 5, 'source': 'train'},
            {'id': 'd', 'state': {'x': 3}, 'value': 7, 'source': 'train'},
            {'id': 'h', 'state': {'x': 4}, 'value': 9, 'source': 'holdout'},
        ], 'holdout_ids': ['h']}
        limited = discover_noisy(data, tolerance=0, max_features=1, max_candidates=1, max_depth=1)
        self.assertEqual(limited['candidate_count'], 1)
        self.assertGreater(limited['candidate_space_size'], limited['candidate_count'])
        self.assertTrue(limited['candidate_limit_reached'])
        self.assertFalse(limited['search_complete'])
    def test_robust_subset_limit_is_explicit_and_not_overcounted(self):
        from adgi.discovery import discover_robust
        data = {'variables': ['x'], 'observations': [
            {'id': 'a', 'state': {'x': 0}, 'value': 1, 'source': 'train'},
            {'id': 'b', 'state': {'x': 1}, 'value': 3, 'source': 'train'},
            {'id': 'c', 'state': {'x': 2}, 'value': 5, 'source': 'train'},
            {'id': 'd', 'state': {'x': 3}, 'value': 7, 'source': 'train'},
            {'id': 'h', 'state': {'x': 4}, 'value': 9, 'source': 'holdout'},
        ], 'holdout_ids': ['h']}
        result = discover_robust(data, tolerance=0, max_outliers=1, max_subsets=1,
                                 max_features=1, max_candidates=100, max_depth=1)
        self.assertEqual(result['subset_count'], 1)
        self.assertTrue(result['subset_limit_reached'])
        self.assertFalse(result['search_complete'])
    def test_bad_holdout_rejected(self):
        with self.assertRaises(DiscoveryError): discover({'variables':['x'],'holdout_ids':['z'],'observations':[{'id':'a','state':{'x':1},'value':1},{'id':'b','state':{'x':2},'value':2}]})

    def test_robust_unscorable_exclusion_is_accounted_and_makes_search_incomplete(self):
        from unittest.mock import patch
        from adgi.discovery import discover_robust

        data = {'variables': ['x'], 'observations': [
            {'id': 'a', 'state': {'x': 0}, 'value': 1, 'source': 'train'},
            {'id': 'b', 'state': {'x': 1}, 'value': 3, 'source': 'train'},
            {'id': 'c', 'state': {'x': 2}, 'value': 5, 'source': 'train'},
            {'id': 'd', 'state': {'x': 3}, 'value': 7, 'source': 'train'},
        ]}
        fitted_model = {
            'features': ['x', '1'],
            'coefficients': {'x': '1', '1': '0'},
            'status': 'tolerance_fit_with_redundancy',
            'holdout_pass': True,
            'complexity': 2,
            'sum_squared_residual': '0',
        }
        def feature_value(state):
            if state['x'] == 0:
                raise KeyError('x')
            return state['x']

        with patch('adgi.discovery.discover_noisy', side_effect=[
            {'status': 'baseline', 'results': [], 'candidate_limit_reached': False,
             'candidate_manifest_truncated': False},
            *[{'results': [fitted_model], 'candidate_limit_reached': False,
               'candidate_manifest_truncated': False} for _ in range(4)],
        ]), patch('adgi.discovery.generate_features', return_value={
            'x': (feature_value, 1)
        }):
            result = discover_robust(
                data, tolerance=0, max_outliers=1, max_subsets=4,
                max_features=1, max_candidates=10, max_depth=1,
            )

        self.assertEqual(result['unscorable_hypothesis_count'], 1)
        self.assertEqual(
            result['unscorable_hypotheses'][0]['reason_code'],
            'MISSING_FEATURE_OR_STATE_KEY',
        )
        self.assertEqual(
            result['unscorable_hypotheses'][0]['removed_observation_ids'],
            ['a'],
        )
        self.assertFalse(result['search_complete'])
        self.assertFalse(result['subset_limit_reached'])
        self.assertIn('in_incomplete_search', result['status'])

if __name__=='__main__': unittest.main()
