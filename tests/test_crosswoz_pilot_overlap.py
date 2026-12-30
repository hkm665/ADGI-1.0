import unittest

from scripts.prepare_crosswoz_eval_corpus import (
    build_pilot_overlap_index,
    has_pilot_overlap,
)


class CrossWOZPilotOverlapTests(unittest.TestCase):
    def test_detects_long_copied_span_after_role_and_whitespace_normalization(self):
        copied = (
            "这是一段用于验证训练集与独立评估集重叠检测的中文文本，"
            "其中包含足够长的连续内容，应该在角色标签和空白格式发生变化后仍然被识别。"
        )
        index = build_pilot_overlap_index([f"User:\\n{copied}"])
        candidate = f"用户：\\n{copied[12:]} 后面还有新内容。"
        self.assertTrue(has_pilot_overlap(candidate, index))

    def test_does_not_flag_generic_short_phrase_as_overlap(self):
        index = build_pilot_overlap_index(["hello there, how are you doing today?"])
        self.assertFalse(has_pilot_overlap("hello there", index))

    def test_detects_exact_short_document(self):
        index = build_pilot_overlap_index(["你好"])
        self.assertTrue(has_pilot_overlap("用户：你好", index))

    def test_rejects_unreasonably_small_shingle_threshold(self):
        with self.assertRaises(ValueError):
            build_pilot_overlap_index(["some text"], min_overlap_chars=8)


if __name__ == "__main__":
    unittest.main()
