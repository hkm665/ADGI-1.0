import json, unittest
from pathlib import Path
from adgi.unsupervised_chinese import train_raw_chinese, segment_raw_chinese, evaluate_segmentation
ROOT=Path(__file__).resolve().parents[1]
CORPUS=json.loads((ROOT/'examples/chinese_raw/seed.json').read_text(encoding='utf-8'))

class ChineseSegmentationQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model=train_raw_chinese(CORPUS)
    def test_three_regression_sentences_have_expected_boundaries(self):
        expected={
          '自然语言理解需要分析上下文信息':['自然语言','理解','需要','分析','上下文信息'],
          '深度学习使用神经网络处理数据':['深度学习','使用','神经网络','处理','数据'],
          '模型通过训练数据学习语言规律':['模型','通过训练','数据','学习','语言','规律'],
        }
        for sentence,tokens in expected.items():
            with self.subTest(sentence=sentence):
                result=segment_raw_chinese(sentence,self.model)
                self.assertEqual(result['tokens'],tokens)
                self.assertEqual(''.join(result['tokens']),sentence)
    def test_unknown_out_of_domain_phrase_is_not_forced_into_characters(self):
        text='他昨天在宁波买了一台新电脑'
        result=segment_raw_chinese(text,self.model)
        self.assertEqual(result['tokens'],[text])
        self.assertEqual(result['unknown_token_count'],1)
    def test_n_best_paths_are_returned_and_ranked(self):
        result=segment_raw_chinese('机器学习能够处理自然语言',self.model,n_best=5)
        self.assertGreaterEqual(len(result['alternatives']),2)
        costs=[x['mdl_cost_bits'] for x in result['alternatives']]
        self.assertEqual(costs,sorted(costs))
    def test_dictionary_fragments_covered_by_longer_candidate_are_removed(self):
        vocab=self.model['vocabulary']
        self.assertNotIn('器学习',vocab)
        self.assertNotIn('型可以',vocab)
        self.assertNotIn('文信息',vocab)
    def test_candidate_requires_non_degenerate_internal_boundary(self):
        for item in self.model['vocabulary'].values():
            self.assertTrue((item['left_context_count']>=2 and item['left_entropy']>0) or
                            (item['right_context_count']>=2 and item['right_entropy']>0))
    def test_mdl_objective_is_explicit(self):
        self.assertEqual(self.model['mdl']['objective'],'L(dictionary)+L(corpus|dictionary)')
    def test_separate_gold_holdout_reports_boundary_metrics(self):
        benchmark=json.loads((ROOT/'examples/chinese_raw/heldout_gold.json').read_text(encoding='utf-8'))
        report=evaluate_segmentation(self.model,benchmark)
        self.assertEqual(report['case_count'],4)
        self.assertEqual(report['exact_match_count'],4)
        self.assertEqual(report['boundary_f1'],1.0)
        self.assertIn('not used for model training',report['split'])
    def test_gold_benchmark_cannot_silently_change_training(self):
        benchmark={'cases':[{'text':'错误句子','tokens':['错','误','句','子']} ]}
        report=evaluate_segmentation(self.model,benchmark)
        self.assertEqual(report['exact_match_count'],0)

if __name__=='__main__': unittest.main()
