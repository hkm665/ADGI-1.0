import json
import tempfile
import unittest
from pathlib import Path

from adgi import audit_architecture, describe_capabilities
from adgi.runtime import _HANDLERS, run_workflow

ROOT = Path(__file__).resolve().parents[1]


class CapabilityRegistryTests(unittest.TestCase):
    def test_registered_capabilities_are_runtime_reachable(self):
        catalog = describe_capabilities()
        self.assertGreaterEqual(len(catalog), 25)
        for item in catalog:
            self.assertIn(item['task_type'], _HANDLERS)
            self.assertTrue(item['module'])
            self.assertTrue(item['input_contract'])

    def test_semantic_grounding_suite_runs_through_one_runtime(self):
        workflow = json.loads((ROOT / 'examples/workflows/alpha53_semantic_grounding_suite.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / 'state.json', run_id='alpha53-semantic-suite')
        self.assertEqual(report['summary']['task_count'], 9)
        self.assertEqual(report['summary']['failed'], 0, msg=json.dumps(report['tasks'], ensure_ascii=False))
        self.assertEqual(report['summary']['succeeded'], 9)
        self.assertEqual(report['cognitive_state']['claim_status_counts']['conditional'], 9)

    def test_architecture_audit_reports_import_graph_and_islands(self):
        report = audit_architecture(ROOT)
        self.assertGreaterEqual(report['module_count'], 50)
        self.assertIn('adgi.runtime', report['runtime_reachable_modules'])
        self.assertIn('adgi', report['runtime_reachable_modules'])
        self.assertIn('adgi.capability_registry', report['runtime_reachable_modules'])
        self.assertIn('adgi.nlp_system', report['standalone_api_modules'])
        self.assertIn('adgi.nlp_system', report['standalone_api_notes'])
        self.assertEqual(report['module_count'], report['runtime_reachable_count'] + report['unreachable_count'])
        self.assertIn('limitations', report)
        self.assertIn('adgi.nlp_system', report['standalone_subsystems'])
        self.assertIn('adgi.nlp_system', report['unreachable_modules'])
        self.assertEqual(report['unreachable_non_entrypoint_count'], 0)

    def test_cli_audit_and_capabilities(self):
        import subprocess, sys
        audit = subprocess.run([sys.executable, '-m', 'adgi', 'audit', '--project-root', str(ROOT),
                                '--output', str(ROOT / 'artifacts' / 'test_architecture_audit.json')],
                               cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(audit.returncode, 0, msg=audit.stdout + audit.stderr)
        caps = subprocess.run([sys.executable, '-m', 'adgi', 'capabilities'], cwd=ROOT,
                              text=True, capture_output=True)
        self.assertEqual(caps.returncode, 0, msg=caps.stdout + caps.stderr)
        parsed = json.loads(caps.stdout)
        self.assertGreaterEqual(len(parsed['runtime_task_types']), 25)


if __name__ == '__main__':
    unittest.main()
