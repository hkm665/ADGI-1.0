import unittest
from adgi.dialogue_understanding import DialogueUnderstanding
from adgi.coreference_resolution import CoreferenceResolver, Mention
from adgi.dialogue_cognition_runtime import DialogueCognitionRuntime

class DialogueUnderstandingTests(unittest.TestCase):
    def test_question_is_not_asserted(self):
        d=DialogueUnderstanding(); r=d.process("t1","系统已经上线了吗？")
        self.assertEqual(r.acts,["QUESTION"]); self.assertEqual(d.claims,[])
    def test_assertion_and_question_mixed(self):
        d=DialogueUnderstanding(); r=d.process("t1","是否上线？系统已经完成部署。")
        self.assertEqual(len(r.unresolved),1); self.assertEqual(len(r.claims),1)
    def test_correction_supersedes(self):
        d=DialogueUnderstanding(); d.process("t1","系统是成功的。")
        d.process("t2","更正：系统不是成功的，而是失败的。")
        self.assertEqual(d.claims[0].status,"SUPERSEDED")
        self.assertIn("失败",d.claims[-1].text)
    def test_conflict_is_retained(self):
        d=DialogueUnderstanding(); d.process("t1","系统是成功的。")
        d.process("t2","系统不是成功的。")
        self.assertEqual(d.claims[0].status,"DISPUTED")
        self.assertEqual(d.claims[1].status,"DISPUTED")
    def test_duplicate_turn_rejected(self):
        d=DialogueUnderstanding(); d.process("t1","已完成。")
        with self.assertRaises(ValueError): d.process("t1","再次完成。")

class CoreferenceTests(unittest.TestCase):
    def test_single_person_resolves(self):
        r=CoreferenceResolver().resolve("他已经提交。",[Mention("小王","person")])
        self.assertEqual(r[0].antecedent,"小王")
    def test_multiple_people_ambiguous(self):
        r=CoreferenceResolver().resolve("他们已经提交。",[Mention("小王","person"),Mention("小李","person")])
        self.assertEqual(r[0].status,"ambiguous")
    def test_no_antecedent_unresolved(self):
        r=CoreferenceResolver().resolve("他已经提交。",[])
        self.assertEqual(r[0].status,"unresolved")

class RuntimeTests(unittest.TestCase):
    def test_cross_turn_context_and_provenance(self):
        rt=DialogueCognitionRuntime()
        rt.process("t1","小王在实验室。",[("小王","person"),("实验室","place")])
        out=rt.process("t2","他在那里。")
        refs={x.mention:x for x in out.references}
        self.assertEqual(refs["他"].antecedent,"小王")
        self.assertEqual(refs["那里"].antecedent,"实验室")
        self.assertEqual(out.transcript_size,2)
    def test_ambiguous_reference_does_not_guess(self):
        rt=DialogueCognitionRuntime()
        rt.process("t1","两人到场。",[("小王","person"),("小李","person")])
        out=rt.process("t2","他们已经离开。")
        self.assertEqual(out.references[0].status,"ambiguous")

if __name__ == "__main__": unittest.main()
