import unittest, tempfile
from pathlib import Path
from adgi.runtime import run_workflow
from adgi.language_world_state import interpret_sentence_to_world_state, WorldStateLanguageError

class ChineseWorldStateTests(unittest.TestCase):
    def test_purchase_sentence_changes_ownership_state(self):
        result=interpret_sentence_to_world_state('小明买了一台电脑')
        self.assertEqual(result['status'],'interpreted')
        self.assertEqual(result['event']['actor'],'小明')
        self.assertEqual(result['event']['action'],'buy')
        self.assertEqual(result['event']['object'],'电脑')
        self.assertEqual(result['state_delta'][0]['predicate'],'owns')
        self.assertEqual(result['state_after']['facts'],[{'predicate':'owns','subject':'小明','object':'电脑'}])
        self.assertIn('purchase_price_and_money_balance',result['unresolved'])
    def test_negative_event_does_not_change_state(self):
        before={'facts':[{'predicate':'owns','subject':'小明','object':'电脑'}]}
        result=interpret_sentence_to_world_state('小明没有买一台电脑',before)
        self.assertTrue(result['event']['negated'])
        self.assertEqual(result['state_delta'],[])
        self.assertEqual(result['state_after'],before)
    def test_sell_removes_ownership(self):
        before={'facts':[{'predicate':'owns','subject':'小明','object':'电脑'}]}
        result=interpret_sentence_to_world_state('小明卖掉了电脑',before)
        self.assertEqual(result['state_after']['facts'],[])
    def test_unknown_sentence_abstains_without_mutation(self):
        before={'facts':[]}
        result=interpret_sentence_to_world_state('昨天的天气很好',before)
        self.assertEqual(result['status'],'unknown')
        self.assertEqual(result['state_delta'],[])
        self.assertEqual(result['state_after'],before)
    def test_runtime_capability_executes_sentence_to_state(self):
        workflow={"schema_version":1,"name":"world-state-test","tasks":[
          {"id":"event","type":"chinese_sentence_to_world_state","input":{"text":"小明买了一台电脑","state":{"facts":[]},"language_model":{"schema_version":1,"weights":{},"fingerprint":"test"},"action_model":{"schema_version":1,"schemas":{},"action_clusters":[]}}}]}
        with tempfile.TemporaryDirectory() as temp:
            report=run_workflow(workflow,state_path=Path(temp)/'state.json',run_id='world-state-test')
        self.assertEqual(report['status'],'succeeded')
        self.assertEqual(report['tasks'][0]['output']['status'],'unknown')
        self.assertFalse(report['tasks'][0]['output']['state_mutated'])
    def test_rejects_malformed_state(self):
        with self.assertRaises(WorldStateLanguageError):
            interpret_sentence_to_world_state('小明买了一台电脑',{'facts':'bad'})

if __name__=='__main__': unittest.main()
