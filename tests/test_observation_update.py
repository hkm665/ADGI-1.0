import copy
import json
import tempfile
import unittest
from pathlib import Path
from fractions import Fraction

from adgi.experiment_design import design_discriminating_observations
from adgi.observation_update import ObservationUpdateError, ingest_and_reassess

BASE = {
 "source_context":{"variables":{"x":{"meaning":"load","unit":"u"},"y":{"meaning":"setting","unit":"level"}}},
 "target_context":{"variables":{"a":{"meaning":"load","unit":"u"},"b":{"meaning":"setting","unit":"level"}}},
 "variable_mapping":{"x":"a","y":"b"},
 "source_model":{"coefficients":{"x":1,"y":1},"intercept":0},
 "target_observations":[
  {"id":"m1","state":{"a":0,"b":0},"value":0,"source":"test"},
  {"id":"m2","state":{"a":1,"b":0},"value":1,"source":"test"},
  {"id":"m3","state":{"a":0,"b":1},"value":1,"source":"test"},
  {"id":"m4","state":{"a":2,"b":3},"value":4,"source":"test"}]
}

def make_observation(design, value=None, **overrides):
    state = design['proposed_observations'][0]['state']
    model = design['candidate_models'][0]
    from adgi.observation_update import _predict
    from adgi.relation_reasoning import _frac
    measured = str(_predict(model['coefficients'], {k:_frac(v) for k,v in state.items()})) if value is None else value
    item = {"id":"field-1", "record_status":"actual_measured", "state":state,
            "value":measured, "unit":"output-u", "observed_at":"2026-12-12T10:00:00+08:00",
            "source":"sensor-A", "method":"calibrated protocol", "independence_group":"sensor-A-batch-1",
            "record_ref":"log://sensor-A/1"}
    item.update(overrides)
    return item

class ObservationUpdateTests(unittest.TestCase):
    def setUp(self):
        self.design = design_discriminating_observations(BASE, points_per_variable=5, top_k=5)

    def test_ingests_actual_observation_and_keeps_claims_provisional(self):
        result = ingest_and_reassess(self.design, [make_observation(self.design)])
        self.assertEqual(result['status'], 'observations_ingested')
        self.assertEqual(result['observation_count'], 1)
        self.assertTrue(all(x['claim_status'] == 'candidate' for x in result['candidate_model_updates']))
        self.assertIn('not globally validated', ' '.join(result['update_policy']))

    def test_simulated_or_proposed_data_cannot_enter_evidence(self):
        obs = make_observation(self.design, record_status='simulated')
        with self.assertRaises(ObservationUpdateError):
            ingest_and_reassess(self.design, [obs])

    def test_missing_provenance_is_rejected(self):
        obs = make_observation(self.design)
        del obs['record_ref']
        with self.assertRaises(ObservationUpdateError):
            ingest_and_reassess(self.design, [obs])

    def test_inconsistent_units_are_rejected(self):
        obs = make_observation(self.design, unit='different-unit')
        with self.assertRaises(ObservationUpdateError):
            ingest_and_reassess(self.design, [obs], output_unit='output-u')

    def test_duplicate_ids_are_rejected(self):
        obs = make_observation(self.design)
        with self.assertRaises(ObservationUpdateError):
            ingest_and_reassess(self.design, [obs, copy.deepcopy(obs)])

    def test_tolerance_controls_match_assessment(self):
        obs = make_observation(self.design)
        obs['value'] = str(Fraction(obs['value']) + 1)
        exact = ingest_and_reassess(self.design, [obs], tolerance=Fraction(0))
        tolerant = ingest_and_reassess(self.design, [obs], tolerance=Fraction(1))
        self.assertTrue(any(x['assessment'] == 'challenged_by_observed_batch' for x in exact['candidate_model_updates']))
        self.assertTrue(any(x['assessment'] == 'supported_on_observed_batch' for x in tolerant['candidate_model_updates']))

    def test_cognitive_ledger_records_provenance_without_validating_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cognition.json'
            result = ingest_and_reassess(self.design, [make_observation(self.design)], ledger_path=path)
            ledger = json.loads(path.read_text())
            self.assertEqual(result['ledger']['evidence_count'], 1)
            self.assertIn('field-1', ledger['evidence'])
            self.assertTrue(all(c['status'] == 'candidate' for c in ledger['claims'].values()))

    def test_timestamp_must_be_iso8601(self):
        obs = make_observation(self.design, observed_at='yesterday')
        with self.assertRaises(ObservationUpdateError):
            ingest_and_reassess(self.design, [obs])

if __name__ == '__main__':
    unittest.main()
