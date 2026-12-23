import unittest
from adgi.experiment_cycle import start_cycle, ingest_round_observation, ExperimentCycleError

class ExperimentCycleTests(unittest.TestCase):
    def dataset(self):
        return {'variables':['x'], 'observations':[
            {'id':'a','state':{'x':'0'},'value':'1.02','source':'fixture'},
            {'id':'b','state':{'x':'1'},'value':'2.98','source':'fixture'},
            {'id':'c','state':{'x':'2'},'value':'5.03','source':'fixture'}]}
    def observation(self, **kw):
        o={'id':'m1','x':'3','value':'7','unit':'units','observed_at':'2026-12-12T10:00:00+00:00',
           'source':'lab-log','method':'instrument-A','independence_group':'batch-1',
           'record_ref':'record-001','record_status':'actual_measured'}
        o.update(kw); return o
    def cycle(self, **kw):
        return start_cycle(self.dataset(), x_variable='x', tolerance='0.1', domain_min=-5,
                           domain_max=10, max_rounds=4, output_unit='units', **kw)
    def test_start_creates_round_and_does_not_mutate_source(self):
        d=self.dataset(); c=start_cycle(d,x_variable='x',tolerance='0.1',domain_min=-5,domain_max=10,output_unit='units')
        self.assertEqual(len(d['observations']),3); self.assertEqual(len(c['rounds']),1)
        self.assertEqual(c['status'],'continue')
    def test_actual_measurement_ingested_and_cycle_recomputed(self):
        c=self.cycle(); n=ingest_round_observation(c,self.observation())
        self.assertEqual(len(c['observations']),0); self.assertEqual(len(n['observations']),1)
        self.assertEqual(len(n['rounds']),2); self.assertEqual(n['status'],'continue')
        self.assertFalse(n['observations'][0]['source_authenticated'])
    def test_simulation_rejected(self):
        c=self.cycle()
        with self.assertRaises(ExperimentCycleError): ingest_round_observation(c,self.observation(record_status='simulated'))
    def test_missing_provenance_rejected(self):
        c=self.cycle(); o=self.observation(); del o['method']
        with self.assertRaises(ExperimentCycleError): ingest_round_observation(c,o)
    def test_unit_mismatch_rejected(self):
        with self.assertRaises(ExperimentCycleError): ingest_round_observation(self.cycle(),self.observation(unit='kg'))
    def test_duplicate_id_rejected(self):
        c=self.cycle(); n=ingest_round_observation(c,self.observation())
        with self.assertRaises(ExperimentCycleError): ingest_round_observation(n,self.observation(x='4',record_ref='record-002'))
    def test_independence_groups_are_reported_not_asserted(self):
        c=self.cycle(); n=ingest_round_observation(c,self.observation())
        self.assertEqual(n['evidence_quality']['independence_group_count'],1)
        self.assertIn('do not prove',n['evidence_quality']['warning'])
    def test_stop_after_round_limit(self):
        c=start_cycle(self.dataset(),x_variable='x',tolerance='0.1',domain_min=-5,domain_max=10,max_rounds=1,output_unit='units')
        self.assertEqual(c['status'],'continue')
        n=ingest_round_observation(c,self.observation())
        self.assertEqual(n['status'],'round_limit_reached')
    def test_cycle_stop_status_rejects_more_measurements(self):
        c=start_cycle(self.dataset(),x_variable='x',tolerance='0.1',domain_min=-5,domain_max=10,max_rounds=1,output_unit='units')
        n=ingest_round_observation(c,self.observation())
        with self.assertRaises(ExperimentCycleError): ingest_round_observation(n,self.observation(id='m2',x='4',record_ref='record-002'))
    def test_unique_parameter_pair_stop(self):
        d={'variables':['x'],'observations':[{'id':'a','state':{'x':'0'},'value':'1'}, {'id':'b','state':{'x':'1'},'value':'3'}]}
        c=start_cycle(d,x_variable='x',tolerance='0',domain_min=-2,domain_max=2,output_unit='units')
        self.assertEqual(c['status'],'parameter_pair_identified_within_model')
    def test_event_sequence_is_append_only(self):
        c=self.cycle(); n=ingest_round_observation(c,self.observation())
        self.assertEqual([e['sequence'] for e in n['events']],[1,2])
        self.assertEqual(len(c['events']),1)

if __name__ == '__main__': unittest.main()
