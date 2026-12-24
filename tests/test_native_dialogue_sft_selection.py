import unittest
from adgi.native_dialogue_sft_data import DialogueExample
from scripts.train_native_dialogue_sft import select

class BilingualSelectionTests(unittest.TestCase):
 def test_limit_is_balanced_between_chinese_and_english(self):
  rows=[DialogueExample(f"{lang}{i}",f"tree-{lang}{i}",lang,(("user","q"),("assistant","a"))) for lang in ("zh","en") for i in range(10)]
  selected=select(rows,8,17)
  counts={lang:sum(x.language==lang for x in selected) for lang in ("zh","en")}
  self.assertEqual(counts,{"zh":4,"en":4})
  self.assertEqual(selected,select(rows,8,17))
 def test_missing_language_fails_closed(self):
  rows=[DialogueExample("e1","t1","en",(("user","q"),("assistant","a"))),DialogueExample("e2","t2","en",(("user","q"),("assistant","a")))]
  with self.assertRaisesRegex(ValueError,"both zh and en"): select(rows,2,17)
if __name__=="__main__": unittest.main()
