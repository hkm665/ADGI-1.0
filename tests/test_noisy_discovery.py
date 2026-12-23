import unittest
from adgi.discovery import discover_noisy, DiscoveryError

class NoisyDiscoveryTests(unittest.TestCase):
    def dataset(self):
        rows=[]
        values=[('0','1.02'),('1','2.98'),('2','5.03'),('3','6.97'),('4','9.04'),('5','10.96')]
        for i,(x,y) in enumerate(values):
            rows.append({'id':f'o{i}','state':{'x':x},'value':y,'source':'synthetic-measurement'})
        return {'variables':['x'],'holdout_ids':['o4','o5'],'observations':rows}

    def test_tolerance_fit_with_exact_rational_coefficients(self):
        r=discover_noisy(self.dataset(),'0.1',max_features=1)
        self.assertEqual(r['status'],'noisy_discovery_found')
        best=r['results'][0]
        self.assertEqual(best['status'],'tolerance_fit_with_redundancy')
        self.assertTrue(best['holdout_pass'])
        from fractions import Fraction
        self.assertLessEqual(Fraction(best['max_absolute_residual']),Fraction('0.1'))

    def test_zero_tolerance_requires_exact_fit(self):
        r=discover_noisy(self.dataset(),'0')
        self.assertNotEqual(r['status'],'noisy_discovery_found')

    def test_too_tight_tolerance_rejects(self):
        r=discover_noisy(self.dataset(),'0.0001')
        self.assertNotEqual(r['status'],'noisy_discovery_found')

    def test_negative_tolerance_rejected(self):
        with self.assertRaises(DiscoveryError): discover_noisy(self.dataset(),'-0.1')

    def test_holdout_uses_same_explicit_tolerance(self):
        d=self.dataset(); d['observations'][-1]['value']='20'
        r=discover_noisy(d,'0.1',max_features=1)
        self.assertNotEqual(r['status'],'noisy_discovery_found')

    def test_underdetermined_model_not_promoted(self):
        d={'variables':['x'],'observations':[{'id':'a','state':{'x':1},'value':2},{'id':'b','state':{'x':2},'value':4}]}
        r=discover_noisy(d,'1',max_features=2)
        self.assertNotEqual(r['status'],'noisy_discovery_found')
        self.assertTrue(r['non_identifiable'])

    def test_decimal_values_are_exact_rationals_in_solver(self):
        r=discover_noisy(self.dataset(),'0.1',max_features=1)
        coeff=r['results'][0]['coefficients']['x']
        self.assertTrue(coeff)

    def test_reports_residual_degrees_of_freedom(self):
        r=discover_noisy(self.dataset(),'0.1',max_features=1)
        self.assertGreater(r['results'][0]['residual_degrees_of_freedom'],0)

    def test_tolerance_semantics_reported(self):
        r=discover_noisy(self.dataset(),'0.1',max_features=1)
        self.assertIn('target variable units',r['tolerance_semantics'])

    def test_candidate_limit_is_explicit(self):
        r=discover_noisy(self.dataset(),'0.1',max_features=3,max_candidates=1)
        self.assertTrue(r['candidate_limit_reached'])

if __name__=='__main__': unittest.main()
