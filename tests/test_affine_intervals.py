import unittest
from fractions import Fraction
from adgi.discovery import DiscoveryError, discover_affine_intervals

class AffineIntervalTests(unittest.TestCase):
    def data(self, ys, holdout=None, xs=None):
        xs = list(range(len(ys))) if xs is None else xs
        return {'variables':['x'], 'observations':[{'id':f'o{i}','state':{'x':x},'value':y,'source':'synthetic'} for i,(x,y) in enumerate(zip(xs,ys))], 'holdout_ids':holdout or []}

    def test_exact_line_zero_tolerance_unique(self):
        r=discover_affine_intervals(self.data([1,3,5,7]),'x',0)
        self.assertEqual(r['status'],'unique_parameter_pair')
        self.assertEqual(r['parameter_ranges']['slope'],['2','2'])
        self.assertEqual(r['parameter_ranges']['intercept'],['1','1'])

    def test_positive_tolerance_region(self):
        r=discover_affine_intervals(self.data([1,3,5,7]),'x',Fraction(1,10))
        self.assertEqual(r['status'],'feasible_parameter_region')
        self.assertLess(Fraction(r['parameter_ranges']['slope'][0]),Fraction(r['parameter_ranges']['slope'][1]))
        self.assertLess(Fraction(r['parameter_ranges']['intercept'][0]),Fraction(r['parameter_ranges']['intercept'][1]))

    def test_infeasible_observations(self):
        r=discover_affine_intervals(self.data([0,100,0,100]),'x',0)
        self.assertEqual(r['status'],'no_feasible_parameter_set')

    def test_unidentifiable_same_x(self):
        r=discover_affine_intervals(self.data([1,2,3],xs=[4,4,4]),'x',1)
        self.assertEqual(r['status'],'unbounded_or_unidentifiable')

    def test_holdout_is_not_used_to_build_region(self):
        d=self.data([1,3,5,7,9],holdout=['o4'])
        r=discover_affine_intervals(d,'x',0)
        self.assertEqual(r['training_count'],4)
        self.assertEqual(r['holdout_count'],1)
        self.assertEqual(r['holdout'][0]['id'],'o4')

    def test_holdout_compatibility_reported(self):
        d=self.data([1,3,5,7,30],holdout=['o4'])
        r=discover_affine_intervals(d,'x',0)
        self.assertFalse(r['holdout_all_individually_compatible'])

    def test_reject_negative_tolerance(self):
        with self.assertRaises(DiscoveryError): discover_affine_intervals(self.data([1,2,3]),'x',-1)

    def test_reject_multiple_variables(self):
        d={'variables':['x','z'],'observations':[{'id':'a','state':{'x':0,'z':1},'value':1},{'id':'b','state':{'x':1,'z':2},'value':2}]}
        with self.assertRaises(DiscoveryError): discover_affine_intervals(d,'x',0)

    def test_fractional_vertices_are_exact(self):
        d=self.data(['1.01','3.02','4.99','7.01'])
        r=discover_affine_intervals(d,'x','0.02')
        self.assertIn(r['status'],('feasible_parameter_region','unique_parameter_pair'))
        for value in r['parameter_ranges']['slope']+r['parameter_ranges']['intercept']:
            Fraction(value)

    def test_ranges_are_projections_not_cartesian_box(self):
        r=discover_affine_intervals(self.data([1,3,5,7]),'x',Fraction(1,10))
        self.assertTrue(any('rectangular ranges' in x for x in r['limitations']))

if __name__=='__main__': unittest.main()
