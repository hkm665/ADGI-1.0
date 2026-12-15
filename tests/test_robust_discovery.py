import json
import unittest
from pathlib import Path
from adgi.discovery import discover_robust, DiscoveryError

class RobustDiscoveryTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).parents[1]/'examples'/'discovery'/'robust_outlier.json'
        self.data=json.loads(path.read_text(encoding='utf-8'))

    def test_detects_candidate_without_mutating_source(self):
        before=json.dumps(self.data,sort_keys=True)
        r=discover_robust(self.data,'0.1',max_features=1)
        self.assertEqual(r['status'],'outlier_hypotheses_found')
        self.assertEqual(json.dumps(self.data,sort_keys=True),before)
        self.assertTrue(any(x['id']=='suspect' for h in r['hypotheses'] for x in h['excluded_observations']))

    def test_holdout_is_never_used_for_exclusion(self):
        r=discover_robust(self.data,'0.1',max_features=1)
        for h in r['hypotheses']:
            self.assertNotIn('h1',[x['id'] for x in h['excluded_observations']])
            self.assertNotIn('h2',[x['id'] for x in h['excluded_observations']])
            self.assertTrue(h['model']['holdout_pass'])

    def test_no_outlier_is_confirmed_or_deleted(self):
        clean=json.loads(json.dumps(self.data))
        clean['observations']=[o for o in clean['observations'] if o['id']!='suspect']
        clean['holdout_ids']=['h1','h2']
        r=discover_robust(clean,'0.1',max_features=1)
        self.assertEqual(r['status'],'no_supported_outlier_hypothesis')

    def test_rejects_too_small_training_set(self):
        d={'variables':['x'],'observations':[{'id':str(i),'state':{'x':i},'value':i} for i in range(3)]}
        with self.assertRaises(DiscoveryError): discover_robust(d,'0.1')

    def test_subset_limit_is_explicit(self):
        r=discover_robust(self.data,'0.1',max_features=1,max_subsets=1)
        self.assertTrue(r['subset_limit_reached'])

    def test_max_outlier_bound(self):
        with self.assertRaises(DiscoveryError): discover_robust(self.data,'0.1',max_outliers=3)

if __name__=='__main__': unittest.main()
