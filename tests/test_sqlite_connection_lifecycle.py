import gc
import tempfile
import unittest
import warnings
from pathlib import Path

from adgi.independent_review_runtime import SQLiteReviewLedger
from adgi.nlp_system import SQLiteConversationStore


class SQLiteConnectionLifecycleTests(unittest.TestCase):
    def test_sqlite_adapters_close_connections_after_every_operation(self):
        with tempfile.TemporaryDirectory() as temp:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ResourceWarning)
                store = SQLiteConversationStore(str(Path(temp) / "conversation.db"))
                store.load("conversation-missing")
                store.lookup_request("conversation-missing", "request-1", "digest")

                ledger = SQLiteReviewLedger(Path(temp) / "review-ledger.db")
                ledger.append({"event_type": "connection-lifecycle-test"})
                ledger.read_events()
                ledger.verify_chain()
                del store, ledger
                gc.collect()

            leaked = [warning for warning in captured
                      if issubclass(warning.category, ResourceWarning)
                      and "unclosed database" in str(warning.message)]
            self.assertEqual(leaked, [])


if __name__ == "__main__":
    unittest.main()
