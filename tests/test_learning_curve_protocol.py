import json
import unittest
from pathlib import Path
from adgi.induced_language_grounding import annotation_learning_curve, InductionError

ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'examples/language_grounding_zh/syntax_transfer_benchmark.json').read_text(encoding='utf-8'))

class LearningCurveProtocolTests(unittest.TestCase):
    def test_repeated_stratified_curve_is_reproducible(self):
        a=annotation_learning_curve(DATA,sizes=[6,12,18],repeats=3,seed=91,epochs=2)
        b=annotation_learning_curve(DATA,sizes=[6,12,18],repeats=3,seed=91,epochs=2)
        self.assertEqual(a,b)
        self.assertEqual([x['annotation_count'] for x in a['curve']],[6,12,18])
        self.assertEqual(a['repeats_per_size'],3)

    def test_every_subset_represents_each_construction(self):
        out=annotation_learning_curve(DATA,sizes=[6,12],repeats=2,epochs=2)
        for run in out['runs']:
            families={next(r['construction'] for r in DATA['training'] if r['id']==rid) for rid in run['training_ids']}
            self.assertEqual(families,set(out['construction_families']))

    def test_fixed_holdout_and_train_ids_are_disjoint(self):
        out=annotation_learning_curve(DATA,sizes=[6,18],repeats=2,epochs=2)
        for run in out['runs']:
            self.assertEqual(run['holdout_ids'],out['fixed_holdout_ids'])
            self.assertFalse(set(run['training_ids']) & set(run['holdout_ids']))

    def test_no_per_thousand_extrapolation_from_small_corpus(self):
        out=annotation_learning_curve(DATA,sizes=[6,18],repeats=2,epochs=2)
        self.assertIsNone(out['f1_gain_per_1000_annotations'])

    def test_rejects_sizes_that_cannot_represent_all_families(self):
        with self.assertRaises(InductionError):
            annotation_learning_curve(DATA,sizes=[5],repeats=1,epochs=2)

if __name__=='__main__': unittest.main()

class StructuralOOVProtocolTests(unittest.TestCase):
    def _dataset(self):
        base=json.loads(json.dumps(DATA))
        for row in base['training']:
            row['skeleton_id']='seen-'+row['construction']
        for row in base['holdout']:
            row['skeleton_id']='seen-'+row['construction']
        # Reserve two probe examples whose construction skeletons never occur in training.
        base['holdout'][0]['skeleton_id']='probe-recursive-modifier'
        base['holdout'][1]['skeleton_id']='probe-serial-action'
        base['fixed_oov_ids']=[base['holdout'][0]['id'],base['holdout'][1]['id']]
        return base

    def test_fixed_skeleton_oov_probe_is_stable_across_curve_sizes(self):
        data=self._dataset()
        out=annotation_learning_curve(data,sizes=[6,12,18],repeats=2,seed=12,epochs=2)
        self.assertEqual(out['fixed_oov_ids'],data['fixed_oov_ids'])
        for point in out['curve']:
            self.assertEqual(point['skeleton_oov_span_f1']['runs'],2)
            self.assertEqual(point['skeleton_oov_span_f1']['mean'],point['fixed_oov_span_f1']['mean'])
        for run in out['runs']:
            self.assertEqual(run['skeleton_oov_span_f1'],run['fixed_oov_span_f1'])

    def test_fixed_oov_probe_rejects_skeleton_leakage(self):
        data=self._dataset()
        data['training'][0]['skeleton_id']=data['holdout'][0]['skeleton_id']
        with self.assertRaises(InductionError):
            annotation_learning_curve(data,sizes=[6],repeats=1,epochs=1)

    def test_missing_explicit_skeleton_ids_do_not_fake_oov_score(self):
        out=annotation_learning_curve(DATA,sizes=[6],repeats=1,epochs=1)
        self.assertIsNone(out['curve'][0]['skeleton_oov_span_f1']['mean'])
