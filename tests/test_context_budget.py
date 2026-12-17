import unittest
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.context_budget import (
    CANONICAL_CONTEXT_WINDOW_TOKENS, ContextBudgetError, calculate_context_budget,
    calculate_context_budget_from_token_count,
)

class ByteTokenizer:
    def encode(self, text, *, add_bos=True, add_eos=False):
        return list(text.encode("utf-8"))

class ContextBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def test_canonical_window_is_256k_tokens(self):
        self.assertEqual(CANONICAL_CONTEXT_WINDOW_TOKENS, 262144)

    def test_counts_exact_serialized_prompt_and_output_reserve(self):
        serialized = "<system>sys</system><history>old</history><user>你好</user><tool>result</tool>"
        budget = calculate_context_budget(
            self.tokenizer, serialized_prompt=serialized, window_tokens=100,
            output_reserve_tokens=10,
        )
        self.assertEqual(budget.prompt_tokens, len(serialized.encode("utf-8")))
        self.assertEqual(budget.total_reserved_tokens, budget.prompt_tokens + 10)

    def test_production_bpe_counts_the_fully_serialized_prompt_across_boundaries(self):
        tokenizer = ByteBPETokenizer.train(["ab", "ab", "ab"], vocab_size=261)
        serialized = "<user>a" + "b</user>"
        independently_counted = (
            len(tokenizer.encode("<user>a", add_bos=False, add_eos=False))
            + len(tokenizer.encode("b</user>", add_bos=False, add_eos=False))
        )
        exact_count = len(tokenizer.encode(serialized, add_bos=False, add_eos=False))
        self.assertLess(exact_count, independently_counted)
        budget = calculate_context_budget(
            tokenizer, serialized_prompt=serialized, window_tokens=100,
            output_reserve_tokens=10,
        )
        self.assertEqual(budget.prompt_tokens, exact_count)

    def test_exact_budget_boundary_is_accepted(self):
        budget = calculate_context_budget(
            self.tokenizer, serialized_prompt="x" * 90, window_tokens=100,
            output_reserve_tokens=10,
        )
        self.assertEqual(budget.total_reserved_tokens, 100)

    def test_over_budget_fails_without_silent_truncation(self):
        with self.assertRaisesRegex(ContextBudgetError, "no content was truncated"):
            calculate_context_budget(
                self.tokenizer, serialized_prompt="x" * 91, window_tokens=100,
                output_reserve_tokens=10,
            )

    def test_precounted_token_budget_uses_same_overflow_contract(self):
        budget = calculate_context_budget_from_token_count(
            90, window_tokens=100, output_reserve_tokens=10,
        )
        self.assertEqual(budget.total_reserved_tokens, 100)
        with self.assertRaisesRegex(ContextBudgetError, "no content was truncated"):
            calculate_context_budget_from_token_count(
                91, window_tokens=100, output_reserve_tokens=10,
            )

    def test_invalid_budget_values_are_rejected(self):
        for kwargs in (
            {"window_tokens": True}, {"window_tokens": 0},
            {"output_reserve_tokens": -1}, {"window_tokens": 100, "output_reserve_tokens": 100},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ContextBudgetError):
                calculate_context_budget(self.tokenizer, serialized_prompt="", **kwargs)

if __name__ == "__main__":
    unittest.main()
