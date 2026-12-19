import unittest

from adgi.induced_language_grounding import _features_for


class ExtendedCharacterFeatureTests(unittest.TestCase):
    def test_extended_profile_marks_cjk_codepoint_without_fstring_escape(self):
        cjk = _features_for(["中"], 0, "O", "extended")
        latin = _features_for(["A"], 0, "O", "extended")
        self.assertIn("is_cjk=1", cjk)
        self.assertIn("cat_c=cjk", cjk)
        self.assertIn("is_cjk=0", latin)
        self.assertIn("cat_c=latin", latin)


if __name__ == "__main__":
    unittest.main()
