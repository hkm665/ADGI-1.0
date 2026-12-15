import unittest
from fractions import Fraction
from adgi.active_experiment import design_next_observation, assimilate_observation
from adgi.discovery import DiscoveryError

class ActiveExperimentTests(unittest.TestCase):
    def data(self):
        return {'variables':['x'], 'holdout_ids':['h1'], 'observations':[
            {'id':'t0','state':{'x':'0'},'value':'1.02','source':'synthetic'},
            {'id':'t1','state':{'x':'1'},'value':'2.98','source':'synthetic'},
            {'id':'t2','state':{'x':'2'},'value':'5.03','source':'synthetic'},
            {'id':'t3','state':{'x':'3'},'value':'6.97','source':'synthetic'},
            {'id':'h1','state':{'x':'4'},'value':'9.04','source':'synthetic'}]}

    def test_design_prefers_unobserved_high_disagreement(self):
        r=design_next_observation(self.data(),'x','0.1',-5,10,5)
        self.assertEqual(r['status'],'observation_proposals_found')
        self.assertTrue(r['proposals'])
        self.assertNotIn(r['proposals'][0]['x'],[0,1,2,3,4])
        self.assertEqual(r['evidence_status'],'design_heuristic_not_observation')
        self.assertGreater(Fraction(r['proposals'][0]['prediction_spread']),0)

    def test_proposals_are_ranked_by_spread(self):
        r=design_next_observation(self.data(),'x','0.1',-5,10,10)
        spreads=[Fraction(p['prediction_spread']) for p in r['proposals']]
        self.assertEqual(spreads,sorted(spreads,reverse=True))

    def test_assimilation_appends_and_recomputes(self):
        d=self.data(); r=assimilate_observation(d,'x',5,11.0,'new1','lab notebook 42','0.1')
        self.assertEqual(r['status'],'observation_assimilated')
        self.assertEqual(len(r['updated_dataset']['observations']),6)
        self.assertEqual(len(d['observations']),5)
        self.assertIn(r['updated_region']['status'],('feasible_parameter_region','unique_parameter_pair','no_feasible_parameter_set'))

    def test_duplicate_id_rejected(self):
        with self.assertRaises(DiscoveryError): assimilate_observation(self.data(),'x',5,11,'t0','source','0.1')

    def test_missing_source_rejected(self):
        with self.assertRaises(DiscoveryError): assimilate_observation(self.data(),'x',5,11,'new',' ','0.1')

    def test_invalid_domain_rejected(self):
        with self.assertRaises(DiscoveryError): design_next_observation(self.data(),'x','0.1',3,2)

    def test_oversized_domain_rejected(self):
        with self.assertRaises(DiscoveryError): design_next_observation(self.data(),'x','0.1',0,20000)

    def test_no_feasible_region_disables_design(self):
        d={'variables':['x'],'observations':[
            {'id':'a','state':{'x':0},'value':0}, {'id':'b','state':{'x':1},'value':100},
            {'id':'c','state':{'x':2},'value':0}, {'id':'d','state':{'x':3},'value':100}]}
        r=design_next_observation(d,'x',0,0,10)
        self.assertEqual(r['status'],'design_unavailable')

    def test_cli_example_shape_has_design(self):
        r=design_next_observation(self.data(),'x','0.1',-5,10,3)
        self.assertEqual(len(r['proposals']),3)
        self.assertIn('training_ids',r['provenance'])

if __name__=='__main__': unittest.main()
