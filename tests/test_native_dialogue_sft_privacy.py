import unittest
from adgi.native_dialogue_sft_data import iter_assistant_examples

class PrivacyFilterTests(unittest.TestCase):
 def test_positive_pii_label_excludes_message_and_descendants(self):
  tree={"message_tree_id":"t","prompt":{"message_id":"u","role":"prompter","lang":"en","text":"hello","labels":{"pii":{"value":0}},"replies":[{"message_id":"a","role":"assistant","lang":"en","text":"phone 123","labels":{"pii":{"value":0.8}},"replies":[{"message_id":"u2","role":"prompter","lang":"en","text":"follow up","replies":[]}]}]}}
  self.assertEqual(list(iter_assistant_examples(tree)),[])
 def test_positive_pii_label_sequence_excludes_message_and_descendants(self):
  tree={"message_tree_id":"t2","prompt":{"message_id":"u","role":"prompter","lang":"en","text":"hello","replies":[{"message_id":"a","role":"assistant","lang":"en","text":"phone 123","labels":[{"name":"pii","value":0.8,"count":1}],"replies":[{"message_id":"u2","role":"prompter","lang":"en","text":"follow up","replies":[]}]}]}}
  self.assertEqual(list(iter_assistant_examples(tree)),[])
if __name__=="__main__": unittest.main()
