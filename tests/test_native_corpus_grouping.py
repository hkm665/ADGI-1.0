import sqlite3
import unittest

from adgi.native_corpus_grouping import DiskBackedDocumentGroups


class DiskBackedDocumentGroupsTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.groups = DiskBackedDocumentGroups(self.db)

    def tearDown(self):
        self.db.close()

    def add(self, *ids):
        for document_id in ids:
            self.groups.add_document(document_id)

    def test_transitive_identity_edges_form_one_component(self):
        self.add("A", "B", "C", "D")
        self.groups.connect_identity("document_family_id", "family-1", "A")
        self.groups.connect_identity("document_family_id", "family-1", "B")
        self.groups.connect_identity("canonical_url", "https://example.test/x", "B")
        self.groups.connect_identity("canonical_url", "https://example.test/x", "C")
        self.assertEqual(self.groups.find("A"), self.groups.find("C"))
        self.assertNotEqual(self.groups.find("A"), self.groups.find("D"))

    def test_identity_namespaces_are_isolated(self):
        self.add("A", "B")
        self.groups.connect_identity("source_document_id", "same-value", "A")
        self.groups.connect_identity("canonical_url", "same-value", "B")
        self.assertNotEqual(self.groups.find("A"), self.groups.find("B"))

    def test_multiple_keys_on_one_document_bridge_components(self):
        self.add("A", "B", "C")
        self.groups.connect_identity("source_document_id", "source-A", "A")
        self.groups.connect_identity("source_document_id", "source-A", "B")
        self.groups.connect_identity("document_family_id", "family-C", "B")
        self.groups.connect_identity("document_family_id", "family-C", "C")
        self.assertEqual(self.groups.find("A"), self.groups.find("C"))

    def test_component_digest_is_independent_of_insertion_order(self):
        first = sqlite3.connect(":memory:")
        second = sqlite3.connect(":memory:")
        try:
            a = DiskBackedDocumentGroups(first)
            b = DiskBackedDocumentGroups(second)
            for item in ("A", "B", "C"):
                a.add_document(item)
            for item in ("C", "A", "B"):
                b.add_document(item)
            a.union("A", "B")
            a.union("B", "C")
            b.union("C", "B")
            b.union("B", "A")
            self.assertEqual(a.component_digest("A"), b.component_digest("C"))
        finally:
            first.close()
            second.close()

    def test_rejects_empty_or_oversized_identity_values(self):
        self.add("A")
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.groups.connect_identity("canonical_url", "   ", "A")
        with self.assertRaisesRegex(ValueError, "4096"):
            self.groups.connect_identity("canonical_url", "x" * 4097, "A")

    def test_rejects_unknown_identity_namespace(self):
        self.add("A")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.groups.connect_identity("other", "value", "A")


if __name__ == "__main__":
    unittest.main()
