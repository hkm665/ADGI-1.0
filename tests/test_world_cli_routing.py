import contextlib, io, json, tempfile, unittest
from pathlib import Path
from adgi.cli import main

class WorldCliRoutingTests(unittest.TestCase):
    def test_world_cli_does_not_fall_back_to_legacy_regex_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'result.json'
            stdout=io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code=main(['world-zh','小明买了一台电脑','--language-model',str(Path(tmp)/'missing-language.json'),
                           '--action-model',str(Path(tmp)/'missing-action.json'),'--output',str(out)])
            self.assertEqual(code,0)
            result=json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual(result['status'],'unknown')
            self.assertEqual(result['event_predictions'], [])
            self.assertEqual(result['proposed_deltas'], [])
            self.assertFalse(result['state_mutated'])
            self.assertEqual(result['reason'], 'trained language and action models are required')

if __name__=='__main__': unittest.main()
