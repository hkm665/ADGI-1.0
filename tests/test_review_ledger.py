import json, os, sqlite3, tempfile, threading, unittest
from adgi.independent_review_runtime import IndependentReviewError, SQLiteReviewLedger

class SQLiteReviewLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=os.path.join(self.temp.name,"ledger.sqlite3")
        self.ledger=SQLiteReviewLedger(self.path)
    def tearDown(self):
        self.temp.cleanup()
    def test_append_chain_and_reopen(self):
        a=self.ledger.append({"kind":"review","id":"a"})
        b=self.ledger.append({"kind":"rebuttal","id":"b"})
        self.assertEqual(a["sequence"],1)
        self.assertEqual(b["previous_digest"],a["event_digest"])
        self.assertTrue(SQLiteReviewLedger(self.path).verify_chain()["valid"])
    def test_update_delete_blocked(self):
        self.ledger.append({"kind":"review"})
        with sqlite3.connect(self.path) as c:
            with self.assertRaises(sqlite3.DatabaseError):
                c.execute("UPDATE review_events SET event_json=? WHERE sequence=1",("{}",))
            with self.assertRaises(sqlite3.DatabaseError):
                c.execute("DELETE FROM review_events WHERE sequence=1")
    def test_tampering_detected(self):
        self.ledger.append({"kind":"review","value":"original"})
        with sqlite3.connect(self.path) as c:
            c.execute("DROP TRIGGER review_events_no_update")
            c.execute("UPDATE review_events SET event_json=? WHERE sequence=1",(json.dumps({"kind":"review","value":"tampered"}),))
        report=self.ledger.verify_chain()
        self.assertFalse(report["valid"])
        self.assertEqual(report["reason"],"event_digest_mismatch")
    def test_concurrent_append(self):
        errors=[]
        def write(i):
            try: self.ledger.append({"kind":"review","i":i})
            except Exception as exc: errors.append(exc)
        threads=[threading.Thread(target=write,args=(i,)) for i in range(12)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        report=self.ledger.verify_chain()
        self.assertEqual(errors,[])
        self.assertTrue(report["valid"])
        self.assertEqual(report["event_count"],12)
    def test_invalid_inputs(self):
        with self.assertRaises(IndependentReviewError):
            self.ledger.append(["bad"])
        with self.assertRaises(IndependentReviewError):
            self.ledger.append_review_result({"schema":"wrong"})

if __name__=="__main__":
    unittest.main()
