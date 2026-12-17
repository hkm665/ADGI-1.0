import unittest

from adgi.context_budget import (
    CANONICAL_CONTEXT_WINDOW_TOKENS,
    ContextBudgetError,
    calculate_context_budget,
)


class ByteTokenizer:
    def encode(self, text, *, add_bos=True, add_eos=False):
        return list(text.encode("utf-8"))


class ContextBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def test_canonical_window_is_256k_tokens(self):
        self.assertEqual(CANONICAL_CONTEXT_WINDOW_TOKENS, 262144)

    def test_counts_all_prompt_sections_and_output_reserve(self):
        budget = calculate_context_budget(
            self.tokenizer,
            system="sys",
            history="history",
            current_input="你好",
            retrieved_memory="memory",
            tools="tool",
            window_tokens=100,
            output_reserve_tokens=10,
        )
        self.assertEqual(budget.system_tokens, 3)
        self.assertEqual(budget.history_tokens, 7)
        self.assertEqual(budget.current_input_tokens, 6)
        self.assertEqual(budget.retrieved_memory_tokens, 6)
        self.assertEqual(budget.tool_tokens, 4)
        self.assertEqual(budget.prompt_tokens, 26)
        self.assertEqual(budget.total_reserved_tokens, 36)
        self.assertEqual(budget.remaining_prompt_tokens, 64)

    def test_exact_budget_boundary_is_accepted(self):
        budget = calculate_context_budget(
            self.tokenizer,
            current_input="x" * 90,
            window_tokens=100,
            output_reserve_tokens=10,
        )
        self.assertEqual(budget.total_reserved_tokens, 100)

    def test_over_budget_fails_without_silent_truncation(self):
        with self.assertRaisesRegex(ContextBudgetError, "no content was truncated"):
            calculate_context_budget(
                self.tokenizer,
                current_input="x" * 91,
                window_tokens=100,
                output_reserve_tokens=10,
            )

    def test_output_reserve_is_inside_total_window(self):
        with self.assertRaises(ContextBudgetError):
            calculate_context_budget(
                self.tokenizer,
                current_input="x" * 91,
                window_tokens=100,
                output_reserve_tokens=20,
            )

    def test_invalid_budget_values_are_rejected(self):
        for kwargs in (
            {"window_tokens": True},
            {"window_tokens": 0},
            {"output_reserve_tokens": -1},
            {"output_reserve_tokens": 100},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ContextBudgetError):
                calculate_context_budget(self.tokenizer, **kwargs)


if __name__ == "__main__":
    unittest.main()
