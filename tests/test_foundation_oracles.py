import unittest

from adgi.foundation_oracles import (
    FoundationOracleError, run_foundation_oracle, run_json_parse_oracle,
    run_python_compile_oracle, run_sqlite_query_oracle,
)


class FoundationOracleTests(unittest.TestCase):
    def test_json_oracle_parses_and_checks_expected_value(self):
        result = run_json_parse_oracle({"text": '{"a":1}', "expected_value": {"a": 1}})
        self.assertEqual(result["status"], "parsed")
        self.assertTrue(result["matched"])

    def test_json_oracle_rejects_duplicate_keys_and_nonstandard_numbers(self):
        duplicate = run_json_parse_oracle({"text": '{"a":1,"a":2}', "expected_status": "rejected"})
        nonstandard = run_json_parse_oracle({"text": '{"a":NaN}', "expected_status": "rejected"})
        self.assertEqual(duplicate["status"], "rejected")
        self.assertEqual(nonstandard["status"], "rejected")

    def test_python_oracle_compiles_without_executing_source(self):
        source = "raise RuntimeError('must never execute')\nvalue = 1 + 2\n"
        result = run_python_compile_oracle({"source": source, "expected_status": "compiled"})
        self.assertEqual(result["status"], "compiled")
        self.assertEqual(result["oracle_kind"], "python_compile")
        self.assertEqual(result["execution"], "NOT_EXECUTED")

    def test_python_oracle_rejects_syntax_error(self):
        result = run_python_compile_oracle({"source": "def broken(:\n pass", "expected_status": "rejected"})
        self.assertEqual(result["status"], "rejected")
        self.assertIn("SyntaxError", result["error"])

    def test_sqlite_oracle_executes_select_against_ephemeral_database(self):
        case = {
            "tables": [{"name": "employees",
                        "columns": [{"name": "id", "type": "INTEGER", "primary_key": True},
                                    {"name": "name", "type": "TEXT"},
                                    {"name": "salary", "type": "INTEGER"}],
                        "rows": [{"id": 1, "name": "A", "salary": 100},
                                 {"id": 2, "name": "B", "salary": 200}]}],
            "query": "SELECT name, salary FROM employees WHERE salary >= 150 ORDER BY id",
            "expected_rows": [["B", 200]],
        }
        result = run_sqlite_query_oracle(case)
        self.assertEqual(result["status"], "executed")
        self.assertEqual(result["oracle_kind"], "sqlite3_readonly")
        self.assertTrue(result["matched"])
        self.assertEqual(result["side_effects"], "EPHEMERAL_IN_MEMORY_ONLY")

    def test_sqlite_oracle_denies_write_queries(self):
        case = {"tables": [{"name": "t", "columns": [{"name": "v", "type": "INTEGER"}],
                            "rows": [{"v": 1}]}],
                "query": "DELETE FROM t"}
        result = run_sqlite_query_oracle(case)
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(result["denied_actions"])

    def test_sqlite_oracle_denies_unregistered_functions(self):
        case = {"tables": [{"name": "t", "columns": [{"name": "v", "type": "INTEGER"}],
                            "rows": [{"v": 1}]}],
                "query": "SELECT load_extension('x') FROM t"}
        result = run_sqlite_query_oracle(case)
        self.assertEqual(result["status"], "rejected")

    def test_sqlite_oracle_enforces_result_row_budget(self):
        case = {"tables": [{"name": "t", "columns": [{"name": "v", "type": "INTEGER"}],
                            "rows": [{"v": 1}, {"v": 2}]}],
                "query": "SELECT v FROM t"}
        with self.assertRaisesRegex(FoundationOracleError, "max_rows"):
            run_sqlite_query_oracle(case, max_rows=1)


    def test_oracle_is_registered_and_callable_through_capability_registry(self):
        from adgi.capability_registry import CAPABILITIES
        handler = CAPABILITIES["foundation_oracle_run"][0]
        result = handler({"kind": "python_compile",
                          "case": {"source": "value = 1 + 1", "expected_status": "compiled"}})
        self.assertEqual(result["status"], "compiled")
        self.assertTrue(result["matched"])
        self.assertEqual(result["execution"], "NOT_EXECUTED")

    def test_dispatcher_rejects_unknown_oracle_kind(self):
        with self.assertRaisesRegex(FoundationOracleError, "unsupported"):
            run_foundation_oracle("python_exec", {"source": "print(1)"})


if __name__ == "__main__":
    unittest.main()
