import math
import re
from functools import lru_cache
from typing import Iterable, Optional, Union

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from wordfreq import get_frequency_dict

_BULGARIAN_WORD = re.compile(r"[А-Яа-яЍѝ]+")
_LOW_WORD_PROBABILITY = 0.35
_MAX_CANDIDATE_HOTWORDS = 16
_COMMON_BULGARIAN_HOTWORDS = (
    "Здравей, Здравейте, Здрасти, Добро утро, Добър ден, Добър вечер, "
    "Лека нощ, Благодаря, Моля, Как си, Как сте, Извинете, Довиждане"
)


@lru_cache(maxsize=1)
def _bulgarian_frequencies() -> dict[str, float]:
    return get_frequency_dict("bg")


def _one_edit_apart(left: str, right: str) -> bool:
    if abs(len(left) - len(right)) > 1:
        return False

    if len(left) == len(right):
        mismatches = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
        if len(mismatches) <= 1:
            return True
        return (
            len(mismatches) == 2
            and mismatches[1] == mismatches[0] + 1
            and left[mismatches[0]] == right[mismatches[1]]
            and left[mismatches[1]] == right[mismatches[0]]
        )

    shorter, longer = sorted((left, right), key=len)
    short_index = long_index = edits = 0
    while short_index < len(shorter) and long_index < len(longer):
        if shorter[short_index] == longer[long_index]:
            short_index += 1
        else:
            edits += 1
            if edits > 1:
                return False
        long_index += 1
    return True


def _bulgarian_candidates(
    word: str,
    frequencies: dict[str, float],
    limit: int = 8,
) -> list[str]:
    normalized = word.lower()
    candidates = [
        (frequency, candidate)
        for candidate, frequency in frequencies.items()
        if candidate != normalized
        and abs(len(candidate) - len(normalized)) <= 1
        and _one_edit_apart(normalized, candidate)
    ]
    candidates.sort(reverse=True)
    return [candidate for _, candidate in candidates[:limit]]


def _correct_bulgarian_word(word: str, frequencies: dict[str, float]) -> str:
    normalized = word.lower()
    if normalized in frequencies:
        return word

    candidates = [
        (frequencies[candidate], candidate)
        for candidate in _bulgarian_candidates(word, frequencies)
    ]
    if not candidates:
        return word

    candidates.sort(reverse=True)
    best_frequency, best_candidate = candidates[0]
    if len(candidates) > 1 and (
        candidates[1][0] == best_frequency
        or best_frequency < candidates[1][0] * 5
    ):
        return word

    if word.isupper():
        return best_candidate.upper()
    if word.istitle():
        return best_candidate.capitalize()
    return best_candidate


def _correct_bulgarian_text(text: str, frequencies: dict[str, float]) -> str:
    return _BULGARIAN_WORD.sub(
        lambda match: _correct_bulgarian_word(match.group(), frequencies),
        text,
    )


def _low_confidence_hotwords(
    segments: Iterable[object],
    frequencies: dict[str, float],
) -> list[str]:
    candidates: set[str] = set()
    for segment in segments:
        for word in getattr(segment, "words", None) or ():
            if getattr(word, "probability", 1.0) >= _LOW_WORD_PROBABILITY:
                continue
            for detected in _BULGARIAN_WORD.findall(getattr(word, "word", "")):
                candidates.update(_bulgarian_candidates(detected, frequencies))
    return sorted(
        candidates, key=lambda word: frequencies[word], reverse=True
    )[:_MAX_CANDIDATE_HOTWORDS]


def speech_to_text(
    duration_seconds: float = 5.0,
    model: Optional[WhisperModel] = None,
    model_size: str = "medium",
    language: Optional[str] = None,
    sample_rate: int = 16000,
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: int = 4,
    input_device: Optional[Union[int, str]] = None,
    beam_size: int = 5,
    vad_filter: bool = True,
    vad_parameters: Optional[dict[str, int]] = None,
    condition_on_previous_text: bool = False,
    without_timestamps: bool = True,
    initial_prompt: Optional[str] = "Разговор на български език, с правилна пунктуация.",
    no_speech_threshold: float = 0.6,
    log_prob_threshold: float = -1.0,
    correct_spelling: bool = True,
    hotwords: Optional[str] = None,
) -> str:
    """Record from a microphone and always transcribe as Bulgarian.

    ``language`` is kept for compatibility but ignored. ``input_device`` can
    be a sounddevice input-device index or name. The default multilingual
    ``medium`` model is more accurate than ``small``; pass ``model_size`` to
    choose another model. The default prompt biases output toward Bulgarian.
    When enabled, conservative Bulgarian spelling correction changes only
    unknown words with one clear, one-edit match in the word-frequency list.
    Low-confidence words are also re-transcribed with nearby Bulgarian words
    as acoustic hints. Common Bulgarian greetings and phrases are always
    included as hints; ``hotwords`` adds your own vocabulary.
    """
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be a finite positive number")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    frame_count = int(duration_seconds * sample_rate)
    if frame_count == 0:
        raise ValueError("duration_seconds is too short for the selected sample_rate")

    if model is None:
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
    if vad_parameters is None:
        vad_parameters = {"min_silence_duration_ms": 500}

    recording = sd.rec(
        frame_count,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=input_device,
    )
    sd.wait()

    audio = np.asarray(recording, dtype=np.float32).reshape(-1)
    options = dict(
        language="bg",
        beam_size=beam_size,
        vad_filter=vad_filter,
        vad_parameters=vad_parameters,
        condition_on_previous_text=condition_on_previous_text,
        without_timestamps=without_timestamps and not correct_spelling,
        word_timestamps=correct_spelling,
        initial_prompt=initial_prompt,
        no_speech_threshold=no_speech_threshold,
        log_prob_threshold=log_prob_threshold,
    )
    active_hotwords = ", ".join(
        phrase for phrase in (hotwords, _COMMON_BULGARIAN_HOTWORDS) if phrase
    )
    options["hotwords"] = active_hotwords

    segments, _ = model.transcribe(audio, **options)
    segments = list(segments)
    if correct_spelling:
        frequencies = _bulgarian_frequencies()
        candidate_hotwords = _low_confidence_hotwords(segments, frequencies)
        if candidate_hotwords:
            options["hotwords"] = ", ".join(
                part
                for part in (
                    " ".join(candidate_hotwords),
                    hotwords,
                    _COMMON_BULGARIAN_HOTWORDS,
                )
                if part
            )
            retry_segments, _ = model.transcribe(audio, **options)
            retry_segments = list(retry_segments)
            retry_words = {
                word.lower()
                for segment in retry_segments
                for word in _BULGARIAN_WORD.findall(segment.text)
            }
            if any(word in retry_words for word in candidate_hotwords):
                segments = retry_segments

    text = " ".join(segment.text.strip() for segment in segments).strip()
    if correct_spelling and text:
        text = _correct_bulgarian_text(text, _bulgarian_frequencies())
    return text