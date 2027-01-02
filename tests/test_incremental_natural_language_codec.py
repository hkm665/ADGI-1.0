import itertools, unittest
from adgi.natural_language_codec import DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit

class IncrementalCodecEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("a", DICTIONARY_CODE_BASE + 1, "word", "en"),
            InformationUnit("ab", DICTIONARY_CODE_BASE + 2, "phrase", "en"),
            InformationUnit("bc", DICTIONARY_CODE_BASE + 3, "phrase", "en"),
            InformationUnit("abc", DICTIONARY_CODE_BASE + 4, "phrase", "en"),
            InformationUnit("🙂x", DICTIONARY_CODE_BASE + 5, "phrase", "und"),
        ])
    def test_exhaustive_short_inputs_match_reference_dp(self):
        alphabet = "abcx🙂"
        for size in range(5):
            for chars in itertools.product(alphabet, repeat=size):
                text = "".join(chars)
                for bos, eos in ((False,False),(True,False),(False,True),(True,True)):
                    expected = self.codec.encode_with_offsets(text, add_bos=bos, add_eos=eos)
                    actual = list(self.codec.iter_encode_with_offsets(text, add_bos=bos, add_eos=eos))
                    self.assertEqual(actual, expected, msg=repr(text))
    def test_long_text_round_trip_and_exact_offsets(self):
        text = ("abc🙂x---" * 10000)
        spans = list(self.codec.iter_encode_with_offsets(text, add_bos=False, add_eos=False))
        self.assertEqual(self.codec.decode(code for code,_,_ in spans), text)
        self.assertEqual(spans, self.codec.encode_with_offsets(text, add_bos=False, add_eos=False))
    def test_empty_input_special_markers(self):
        self.assertEqual(list(self.codec.iter_encode_with_offsets("", add_bos=True, add_eos=True)), [(1,0,0),(2,0,0)])
if __name__ == "__main__": unittest.main()