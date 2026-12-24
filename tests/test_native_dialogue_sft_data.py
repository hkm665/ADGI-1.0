import json,tempfile,unittest
from pathlib import Path
from adgi.native_dialogue_sft_data import iter_assistant_examples,load_dialogue_jsonl,split_tree_ids

def node(mid,role,text,replies=None,**extra):
 return {"message_id":mid,"role":role,"text":text,"lang":"en","replies":replies or [],**extra}
class DialogueTreeTests(unittest.TestCase):
 def test_branch_paths(self):
  tree={"message_tree_id":"t","prompt":node("u1","prompter","hello",[node("a1","assistant","hi",[node("u2","prompter","why",[node("a2","assistant","because")])]),node("a3","assistant","hey")])}
  rows=list(iter_assistant_examples(tree)); self.assertEqual([x.example_id for x in rows],["a1","a2","a3"])
  self.assertEqual(rows[1].turns,(("user","hello"),("assistant","hi"),("user","why"),("assistant","because")))
 def test_rejects_deleted_reviewed_or_synthetic(self):
  tree={"message_tree_id":"t","prompt":node("u","prompter","hello",[node("a1","assistant","bad",review_result=False),node("a2","assistant","synthetic",synthetic=True),node("a3","assistant","good",review_result=True)])}
  self.assertEqual([x.example_id for x in iter_assistant_examples(tree)],["a3"])
 def test_split_is_deterministic_and_disjoint(self):
  a,b=split_tree_ids([str(i) for i in range(20)],seed=9); self.assertFalse(a&b); self.assertEqual((a,b),split_tree_ids([str(i) for i in range(20)],seed=9))
 def test_loader_rejects_adjacent_same_roles(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"x.jsonl"; p.write_text(json.dumps({"id":"x","tree_id":"t","language":"en","turns":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"},{"role":"assistant","content":"again"}]})+"\n")
   with self.assertRaisesRegex(ValueError,"alternate"): load_dialogue_jsonl(p)
if __name__=="__main__": unittest.main()
