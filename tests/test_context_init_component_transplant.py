import unittest

import torch

from scripts.context_init_component_transplant import (
    BAD_INIT, DATA_SEED, EVAL_SEED, REFERENCE_INIT, build, transplant,
)


class ContextInitComponentTransplantTests(unittest.TestCase):
    def test_transplant_diagnostic_reproduces_the_failing_factorial_cell(self):
        self.assertEqual(BAD_INIT, 65537)
        self.assertEqual(REFERENCE_INIT, 1729)
        self.assertEqual(DATA_SEED, BAD_INIT)
        self.assertEqual(EVAL_SEED, BAD_INIT + 99)

    def test_content_row_transplant_is_scoped_and_preserves_tied_embeddings(self):
        bad = build(65537)
        reference = build(1729)
        before = bad.token_embedding.weight.detach().clone()
        transplant(bad, reference, "content_rows")

        self.assertTrue(torch.equal(
            bad.token_embedding.weight[[40, 41]],
            reference.token_embedding.weight[[40, 41]],
        ))
        untouched = [i for i in range(64) if i not in (40, 41)]
        self.assertTrue(torch.equal(
            bad.token_embedding.weight[untouched],
            before[untouched],
        ))
        self.assertEqual(
            bad.lm_head.weight.data_ptr(),
            bad.token_embedding.weight.data_ptr(),
        )

    def test_target_row_transplant_is_scoped_and_preserves_tied_embeddings(self):
        bad = build(65537)
        reference = build(1729)
        before = bad.token_embedding.weight.detach().clone()
        transplant(bad, reference, "target_rows")

        self.assertTrue(torch.equal(
            bad.token_embedding.weight[[20, 30]],
            reference.token_embedding.weight[[20, 30]],
        ))
        untouched = [i for i in range(64) if i not in (20, 30)]
        self.assertTrue(torch.equal(
            bad.token_embedding.weight[untouched],
            before[untouched],
        ))
        self.assertEqual(
            bad.lm_head.weight.data_ptr(),
            bad.token_embedding.weight.data_ptr(),
        )

    def test_non_embedding_stack_transplant_does_not_change_embeddings(self):
        bad = build(65537)
        reference = build(1729)
        before = bad.token_embedding.weight.detach().clone()
        transplant(bad, reference, "non_embedding_stack")
        self.assertTrue(torch.equal(bad.token_embedding.weight, before))
        self.assertEqual(
            bad.lm_head.weight.data_ptr(),
            bad.token_embedding.weight.data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
