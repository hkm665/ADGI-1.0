import unittest
import torch

from adgi.codebook_registry import (
    create_root_release, extend_release, verify_checkpoint_binding,
    verify_release_chain, migrate_dictionary_model_rows,
)
from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit,
)
from adgi.natural_language_model_interface import (
    FixedWidthCodeEmbedding, FixedWidthCodeOutputHead,
)


class AppendOnlyCodebookRegistryTests(unittest.TestCase):
    def setUp(self):
        self.base = FixedWidthNaturalLanguageCodec([
            InformationUnit("人工智能", DICTIONARY_CODE_BASE + 1, "word", "zh", "ai"),
            InformationUnit("machine learning", DICTIONARY_CODE_BASE + 2, "phrase", "en", "ml"),
        ], version="v1")
        self.root = create_root_release("release-1", self.base)

    def test_extension_preserves_every_old_assignment_and_links_parent_digest(self):
        child = extend_release(
            self.root, release_id="release-2", version="v2",
            additions=[
                InformationUnit("生成式人工智能", DICTIONARY_CODE_BASE + 100, "phrase", "zh", "gen-ai"),
            ],
        )
        self.assertTrue(verify_release_chain(self.root, child))
        self.assertEqual(child.parent_digest, self.root.digest)
        for old in self.root.codec.entries:
            self.assertEqual(
                {x.code: x for x in child.codec.entries}[old.code], old
            )
        text = "生成式人工智能与人工智能"
        self.assertEqual(child.codec.decode(child.codec.encode(text)), text)

    def test_rejects_reuse_of_code_or_surface(self):
        with self.assertRaisesRegex(ValueError, "reuse existing code"):
            extend_release(
                self.root, release_id="release-bad-code", version="v2",
                additions=[InformationUnit("new surface", DICTIONARY_CODE_BASE + 1)],
            )
        with self.assertRaisesRegex(ValueError, "rewrite existing surface"):
            extend_release(
                self.root, release_id="release-bad-surface", version="v2",
                additions=[InformationUnit("人工智能", DICTIONARY_CODE_BASE + 99)],
            )

    def test_checkpoint_binding_is_exact(self):
        binding = self.root.checkpoint_binding()
        self.assertTrue(verify_checkpoint_binding(self.root, binding))
        binding["codebook_digest"] = "0" * 64
        self.assertFalse(verify_checkpoint_binding(self.root, binding))

    def test_model_row_migration_preserves_old_parameters_exactly(self):
        torch.manual_seed(23)
        old_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 2]
        new_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 2, DICTIONARY_CODE_BASE + 99]
        old_e = FixedWidthCodeEmbedding(old_codes, 16)
        old_o = FixedWidthCodeOutputHead(old_codes, 16)
        new_e, new_o, report = migrate_dictionary_model_rows(old_e, old_o, new_codes)
        self.assertEqual(report["preserved_existing_codes"], 2)
        self.assertFalse(report["optimizer_state_migrated"])
        for i in range(2):
            self.assertTrue(torch.equal(old_e.dictionary_embedding.weight[i], new_e.dictionary_embedding.weight[i]))
            self.assertTrue(torch.equal(old_o.dictionary_head.weight[i], new_o.dictionary_head.weight[i]))
            self.assertTrue(torch.equal(old_o.dictionary_head.bias[i], new_o.dictionary_head.bias[i]))
        for name in ("special_embedding", "unicode_high_embedding", "unicode_mid_embedding", "unicode_low_embedding"):
            self.assertTrue(torch.equal(
                getattr(old_e, name).weight, getattr(new_e, name).weight
            ))
        for name in ("kind_head", "special_head", "unicode_high_head", "unicode_mid_head", "unicode_low_head"):
            self.assertTrue(torch.equal(
                getattr(old_o, name).weight, getattr(new_o, name).weight
            ))
            self.assertTrue(torch.equal(
                getattr(old_o, name).bias, getattr(new_o, name).bias
            ))

    def test_migration_uses_canonical_sorted_code_order(self):
        old_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 8]
        old_e = FixedWidthCodeEmbedding(old_codes, 8)
        old_o = FixedWidthCodeOutputHead(old_codes, 8)
        with torch.no_grad():
            old_e.dictionary_embedding.weight[0].fill_(1.0)
            old_e.dictionary_embedding.weight[1].fill_(8.0)
            old_o.dictionary_head.weight[0].fill_(11.0)
            old_o.dictionary_head.weight[1].fill_(18.0)
        # Deliberately pass unsorted codes. Constructors canonicalize them.
        new_codes = [DICTIONARY_CODE_BASE + 99, DICTIONARY_CODE_BASE + 8, DICTIONARY_CODE_BASE + 1]
        new_e, new_o, _ = migrate_dictionary_model_rows(old_e, old_o, new_codes)
        self.assertEqual(new_e.dictionary_codes.tolist(), sorted(new_codes))
        self.assertTrue(torch.equal(new_e.dictionary_embedding.weight[0], old_e.dictionary_embedding.weight[0]))
        self.assertTrue(torch.equal(new_e.dictionary_embedding.weight[1], old_e.dictionary_embedding.weight[1]))
        self.assertTrue(torch.equal(new_o.dictionary_head.weight[0], old_o.dictionary_head.weight[0]))
        self.assertTrue(torch.equal(new_o.dictionary_head.weight[1], old_o.dictionary_head.weight[1]))

    def test_migration_refuses_deletion(self):
        old_e = FixedWidthCodeEmbedding([DICTIONARY_CODE_BASE + 1], 8)
        old_o = FixedWidthCodeOutputHead([DICTIONARY_CODE_BASE + 1], 8)
        with self.assertRaisesRegex(ValueError, "cannot remove"):
            migrate_dictionary_model_rows(old_e, old_o, [])


if __name__ == "__main__":
    unittest.main()
