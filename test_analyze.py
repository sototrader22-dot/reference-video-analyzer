import unittest

import analyze


class LoudnessTests(unittest.TestCase):
    def test_uses_final_summary(self):
        stderr = (
            "I: -60.0 LUFS  LRA: 0.0 LU\n"
            "Summary:\n  I: -22.0 LUFS\n  LRA: 1.0 LU\n"
            "Summary:\n  Integrated loudness:\n    I:   -17.5 LUFS\n"
            "  Loudness range:\n    LRA:   4.2 LU\n"
        )
        self.assertEqual(analyze.parse_loudness(stderr), {"lufs": -17.5, "lra": 4.2})

    def test_ignores_readings_without_summary(self):
        self.assertIsNone(analyze.parse_loudness("I: -20.0 LUFS  LRA: 2.0 LU"))

    def test_incomplete_final_summary(self):
        stderr = "Summary:\n I: -22.0 LUFS\n LRA: 1.0 LU\nSummary:\n I: -17.5 LUFS\n"
        self.assertIsNone(analyze.parse_loudness(stderr))


class SpeechMetricsTests(unittest.TestCase):
    def test_empty_transcript(self):
        self.assertEqual(analyze.speech_metrics([], 5, None), {})

    def test_pause_and_hook_boundaries(self):
        words = [
            {"t0": 0.1, "t1": 0.2, "w": "one"},
            {"t0": 0.4, "t1": 0.5, "w": "two"},
            {"t0": 0.6, "t1": 2.9, "w": "three"},
            {"t0": 3.0, "t1": 4.1, "w": "four"},
        ]
        self.assertEqual(analyze.speech_metrics(words, 5, "en"), {
            "language": "en", "words": 4, "wpm": 60, "first_word_s": 0.1,
            "pauses_0.2s_or_more": 1, "silent_tail_s": 0.9, "hook_3s": "one two three",
        })

    def test_rounds_word_rate_and_silent_tail(self):
        words = [{"t0": 0.5, "t1": 1.6, "w": "hello"}]
        metrics = analyze.speech_metrics(words, 3.456, "en")
        self.assertEqual(metrics["wpm"], 55)
        self.assertEqual(metrics["silent_tail_s"], 1.86)


class PacingCurveTests(unittest.TestCase):
    def test_counts_cuts_per_segment(self):
        # 10 s video: scene starts at 0, 0.5 (opening), 3 (plateau), 6.5 (re-hook), 8 (closing)
        scenes = [(0, 0.5), (0.5, 3), (3, 6.5), (6.5, 8), (8, 10)]
        curve = {c["segment"]: c["cuts"] for c in analyze.pacing_curve(scenes, 10)}
        self.assertEqual(curve["opening 0-8%"], 2)
        self.assertEqual(curve["plateau 8-60%"], 1)
        self.assertEqual(curve["re-hook 60-70%"], 1)
        self.assertEqual(curve["closing 70-100%"], 1)

    def test_rate_is_per_second_of_segment(self):
        curve = analyze.pacing_curve([(0, 1)], 10)
        opening = curve[0]
        self.assertEqual(opening["cuts"], 1)
        self.assertAlmostEqual(opening["cuts_per_s"], round(1 / 0.8, 2))


class SlugTests(unittest.TestCase):
    def test_slug_is_filesystem_safe(self):
        self.assertEqual(analyze.slug("My Video #1 (final)!"), "my-video-1-final")

    def test_slug_falls_back_when_empty(self):
        self.assertEqual(analyze.slug("!!!"), "ref")

    def test_slug_is_capped(self):
        self.assertLessEqual(len(analyze.slug("a" * 200)), 60)


if __name__ == "__main__":
    unittest.main()
