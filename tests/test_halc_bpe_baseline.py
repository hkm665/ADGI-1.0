from __future__ import annotations

import unittest

from scripts.run_halc_bpe_baseline import _train_character_fallback


class CharacterFallbackBaselineTests(unittest.TestCase):
    def test_seen_characters_use_character_ids_and_unseen_unicode_round_trips(self) -> None:
        result = _train_character_fallback(
            ["中文字符", "English text"],
            ["中文🙂e\u0301"],
            repeats=1,
        )
        self.assertTrue(result["exact_round_trip"])
        self.assertGreater(result["actual_vocab_size"], 256)
        self.assertEqual(result["backend"],
                         "Unicode codepoint vocabulary + fixed UTF-8 byte fallback")


if __name__ == "__main__":
    unittest.main()
