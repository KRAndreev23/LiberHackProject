import math
from typing import Optional, Union

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel


def speech_to_text(
    duration_seconds: float = 5.0,
    model: Optional[WhisperModel] = None,
    model_size: str = "small",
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
    initial_prompt: Optional[str] = None,
    no_speech_threshold: float = 0.6,
    log_prob_threshold: float = -1.0,
) -> str:
    """Record from a microphone and always transcribe as Bulgarian.

    ``language`` is kept for compatibility but ignored. ``input_device`` can
    be a sounddevice input-device index or name. Use the multilingual
    ``small`` model, not an English-only model such as ``small.en``.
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

    segments, _ = model.transcribe(
        np.asarray(recording, dtype=np.float32).reshape(-1),
        language="bg",
        beam_size=beam_size,
        vad_filter=vad_filter,
        vad_parameters=vad_parameters,
        condition_on_previous_text=condition_on_previous_text,
        without_timestamps=without_timestamps,
        initial_prompt=initial_prompt,
        no_speech_threshold=no_speech_threshold,
        log_prob_threshold=log_prob_threshold,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()