import unittest
from pdsing.clear_lyrics import word_errors, strict_check

class ClearLyricsTests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(word_errors("We wish you", "We wish you!"), (0, 3))
    def test_dropped_word(self):
        self.assertEqual(word_errors("We wish you", "We wish"), (1, 3))
    def test_added_word(self):
        self.assertEqual(word_errors("We wish you", "We really wish you"), (1, 3))
    def test_wrong_word(self):
        self.assertEqual(word_errors("Merry Christmas", "Mary Christmas"), (1, 2))
    def test_reordered(self):
        self.assertGreater(word_errors("we wish you", "you wish we")[0], 0)
    def test_missing_asr_blocks(self):
        self.assertFalse(strict_check({"skipped": "unavailable"})["ok"])
    def test_exact_lines_pass(self):
        self.assertTrue(strict_check({"ref_words": 3, "lines": [
            {"ref": "we wish you", "heard": "We wish you!"} ]})["ok"])
    def test_wrong_line_blocks(self):
        self.assertFalse(strict_check({"ref_words": 3, "lines": [
            {"ref": "we wish you", "heard": "we wish"} ]})["ok"])
    def test_incomplete_report_blocks(self):
        self.assertFalse(strict_check({"ref_words": 5, "lines": [
            {"ref": "we wish you", "heard": "we wish you"} ]})["ok"])

if __name__ == "__main__":
    unittest.main()
