import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from stt import (
    _bulgarian_frequencies,
    _correct_bulgarian_text,
    speech_to_text,
)


class BulgarianCorrectionTests(unittest.TestCase):
    def test_corrects_clear_single_edit_and_preserves_case_and_punctuation(self) -> None:
        frequencies = {"добър": 0.01, "добре": 0.0001}

        self.assertEqual(
            _correct_bulgarian_text("Добър ден, добр! ", frequencies),
            "Добър ден, добър! ",
        )

    def test_preserves_known_words_and_ambiguous_candidates(self) -> None:
        frequencies = {
            "дом": 0.01,
            "дам": 0.01,
            "ком": 0.001,
        }

        self.assertEqual(
            _correct_bulgarian_text("дом дм", frequencies),
            "дом дм",
        )

    def test_corrects_clear_typo_using_bulgarian_wordlist(self) -> None:
        self.assertEqual(
            _correct_bulgarian_text("Благодря!", _bulgarian_frequencies()),
            "Благодаря!",
        )

    def test_speech_to_text_applies_correction_by_default(self) -> None:
        class FakeModel:
            def transcribe(self, audio, **kwargs):
                self.audio = audio
                self.options = kwargs
                return iter([SimpleNamespace(text="Благодря!")]), None

        model = FakeModel()
        with (
            patch("stt.WhisperModel", return_value=model),
            patch("stt.sd.rec", return_value=np.zeros((80000, 1), dtype=np.float32)),
            patch("stt.sd.wait"),
        ):
            result = speech_to_text()

        self.assertEqual(result, "Благодаря!")
        self.assertIn("Здравей", model.options["hotwords"])
        self.assertIn("Здравейте", model.options["hotwords"])
        self.assertIn("Добро утро", model.options["hotwords"])
        self.assertIn("Благодаря", model.options["hotwords"])

    def test_retranscribes_low_confidence_words_with_bulgarian_candidates(self) -> None:
        class FakeModel:
            def __init__(self) -> None:
                self.calls = 0

            def transcribe(self, audio, **kwargs):
                self.calls += 1
                self.audio = audio
                self.options = kwargs
                if self.calls == 1:
                    words = [
                        SimpleNamespace(word=" добр", probability=0.2),
                        SimpleNamespace(word=" ден", probability=0.9),
                    ]
                    return iter([SimpleNamespace(text="добр ден", words=words)]), None
                return iter([SimpleNamespace(text="Добър ден")]), None

        model = FakeModel()
        with (
            patch("stt.WhisperModel", return_value=model),
            patch("stt.sd.rec", return_value=np.zeros((80000, 1), dtype=np.float32)),
            patch("stt.sd.wait"),
        ):
            result = speech_to_text()

        self.assertEqual(result, "Добър ден")
        self.assertEqual(model.calls, 2)
        self.assertIn("добър", model.options["hotwords"])
        self.assertIn("добре", model.options["hotwords"])
        self.assertTrue(model.options["word_timestamps"])


if __name__ == "__main__":
    unittest.main()
