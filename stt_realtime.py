"""Real-time Bulgarian speech-to-text with faster-whisper.

How it works
------------
1. The microphone is read continuously in 30 ms blocks (sounddevice).
2. A light energy-based VAD (numpy) finds where each utterance starts and ends.
3. While you are still speaking, the audio captured so far is re-transcribed
   about every 0.8 s with fast settings -> ``on_partial`` (text may still change).
4. When you pause, the whole utterance is transcribed once more with the most
   accurate settings -> ``on_final`` (this is the text to keep).

Callbacks run on the worker thread. In a PySide6 app, emit a Qt signal from
them instead of touching widgets directly.

Run ``python stt_realtime.py --help`` for the command-line demo.
"""
from __future__ import annotations

import argparse
import queue
import shutil
import sys
import threading
import time
import traceback
from collections import deque
from typing import Callable, Optional, Union

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
BLOCK_MS = 30
BLOCK_SIZE = SAMPLE_RATE * BLOCK_MS // 1000  # 480 samples

# --- VAD tuning (levels in dB relative to full scale) ----------------------
START_MARGIN_DB = 10.0   # speech must be this far above the noise floor to start
STOP_MARGIN_DB = 6.0     # below this margin counts as silence (hysteresis)
MIN_SPEECH_DB = -55.0    # never treat anything quieter than this as speech
CALIBRATION_BLOCKS = 15  # ~0.45 s of room noise measured at start-up
PREROLL_MS = 300         # audio kept from before speech was detected
MIN_SPEECH_MS = 240      # shorter bursts (clicks, bumps) are discarded

# Whisper sometimes "hears" subtitle credits in noise; drop segments containing these.
HALLUCINATION_SUBSTRINGS = ("субтитри", "amara.org")

DEFAULT_PROMPT = "Разговор на български език, с правилна пунктуация."

TextCallback = Callable[[str, int], None]  # (text, utterance_id)


def _has_cuda() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


class RealtimeTranscriber:
    """Continuous microphone -> Bulgarian text, with partial and final results."""

    def __init__(
        self,
        model_size: Optional[str] = None,
        partial_model_size: Optional[str] = "auto",
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        cpu_threads: int = 4,
        input_device: Optional[Union[int, str]] = None,
        initial_prompt: Optional[str] = DEFAULT_PROMPT,
        hotwords: Optional[str] = None,
        partial_interval_s: float = 0.8,
        hangover_s: float = 0.6,
        max_utterance_s: float = 20.0,
        on_partial: Optional[TextCallback] = None,
        on_final: Optional[TextCallback] = None,
    ) -> None:
        self.device = device or ("cuda" if _has_cuda() else "cpu")
        gpu = self.device == "cuda"
        self.compute_type = compute_type or ("float16" if gpu else "int8")
        # Final model: the most accurate one the hardware can handle.
        self.model_size = model_size or ("large-v3" if gpu else "medium")
        # Partial model: "auto" = a faster model on CPU, the same model on GPU.
        # None = always reuse the final model.
        if partial_model_size == "auto":
            small = self.model_size in ("tiny", "base", "small")
            partial_model_size = None if (gpu or small) else "small"
        self.partial_model_size = partial_model_size

        self.cpu_threads = cpu_threads
        self.input_device = input_device
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords
        self.partial_interval_s = partial_interval_s
        self.hangover_s = hangover_s
        self.max_utterance_s = max_utterance_s
        self.on_partial = on_partial
        self.on_final = on_final

        self._audio_q: queue.Queue = queue.Queue()
        self._cv = threading.Condition()
        self._finals: deque = deque()
        self._partial: Optional[tuple] = None
        self._final_submitted_id = 0
        self._closing = False
        self._stop = threading.Event()
        self._stream: Optional[sd.InputStream] = None
        self._seg_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._model: Optional[WhisperModel] = None
        self._partial_model: Optional[WhisperModel] = None

    # ------------------------------------------------------------------ API
    def start(self) -> None:
        """Load the model(s), then start listening. Blocks while loading."""
        self._load_models()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="stt-worker", daemon=True)
        self._seg_thread = threading.Thread(target=self._segment_loop, name="stt-segmenter", daemon=True)
        self._worker_thread.start()
        self._seg_thread.start()
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            device=self.input_device,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        """Stop listening; the phrase in progress is still transcribed and delivered."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._stop.set()
        if self._seg_thread is not None:
            self._seg_thread.join()
        with self._cv:
            self._closing = True
            self._cv.notify_all()
        if self._worker_thread is not None:
            self._worker_thread.join()

    # --------------------------------------------------------------- models
    def _load(self, size: str) -> WhisperModel:
        return WhisperModel(
            size,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
        )

    def _load_models(self) -> None:
        self._model = self._load(self.model_size)
        if self.partial_model_size and self.partial_model_size != self.model_size:
            self._partial_model = self._load(self.partial_model_size)
        else:
            self._partial_model = self._model
        for model in {id(m): m for m in (self._model, self._partial_model)}.values():
            self._warm_up(model)

    @staticmethod
    def _warm_up(model: WhisperModel) -> None:
        """Run once so the first real phrase is not slowed by lazy initialisation."""
        noise = (np.random.default_rng(0).standard_normal(SAMPLE_RATE) * 0.01).astype(np.float32)
        segments, _ = model.transcribe(
            noise, language="bg", beam_size=1, vad_filter=False, without_timestamps=True
        )
        list(segments)

    # ---------------------------------------------------------- audio input
    def _audio_callback(self, indata, frames, time_info, status) -> None:
        self._audio_q.put_nowait(indata[:, 0].copy())

    def _segment_loop(self) -> None:
        """Split the audio stream into utterances and hand them to the worker."""
        hang_blocks = max(1, int(self.hangover_s * 1000 / BLOCK_MS))
        max_blocks = int(self.max_utterance_s * 1000 / BLOCK_MS)
        min_speech_blocks = MIN_SPEECH_MS // BLOCK_MS
        preroll: deque = deque(maxlen=PREROLL_MS // BLOCK_MS)
        calibration: list = []
        noise_db = -60.0
        utterance: list = []
        speaking = False
        loud_run = silence_run = speech_blocks = 0
        utt_id = 0
        last_partial = 0.0

        def finish() -> None:
            nonlocal utterance, speaking, loud_run, silence_run, speech_blocks
            if speech_blocks >= min_speech_blocks:
                self._submit_final(utt_id, np.concatenate(utterance))
            utterance = []
            speaking = False
            loud_run = silence_run = speech_blocks = 0
            preroll.clear()

        while True:
            try:
                block = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue

            level_db = 20.0 * np.log10(float(np.sqrt(np.mean(block * block))) + 1e-10)

            if len(calibration) < CALIBRATION_BLOCKS:  # measure the room noise first
                calibration.append(level_db)
                noise_db = max(-80.0, float(np.median(calibration)))
                preroll.append(block)
                continue

            loud = level_db > max(noise_db + START_MARGIN_DB, MIN_SPEECH_DB)

            if not speaking:
                preroll.append(block)
                if not loud:
                    # Follow noise drops quickly, rises slowly.
                    alpha = 0.2 if level_db < noise_db else 0.01
                    noise_db = max(-80.0, noise_db + alpha * (level_db - noise_db))
                    loud_run = 0
                else:
                    loud_run += 1
                    if loud_run >= 2:  # two loud blocks in a row = speech started
                        speaking = True
                        utt_id += 1
                        utterance = list(preroll)
                        silence_run = 0
                        speech_blocks = loud_run
                        last_partial = time.monotonic()
                continue

            utterance.append(block)
            quiet = level_db < max(noise_db + STOP_MARGIN_DB, MIN_SPEECH_DB - 3.0)
            if quiet:
                silence_run += 1
            else:
                silence_run = 0
                speech_blocks += 1

            now = time.monotonic()
            if speech_blocks >= min_speech_blocks and now - last_partial >= self.partial_interval_s:
                self._submit_partial(utt_id, np.concatenate(utterance))
                last_partial = now

            if silence_run >= hang_blocks or len(utterance) >= max_blocks:
                finish()

        if speaking:  # stop() was called mid-phrase: still deliver it
            finish()

    # ------------------------------------------------------- job scheduling
    def _submit_partial(self, utt_id: int, audio: np.ndarray) -> None:
        with self._cv:
            self._partial = (utt_id, audio)  # only the newest partial matters
            self._cv.notify()

    def _submit_final(self, utt_id: int, audio: np.ndarray) -> None:
        with self._cv:
            self._final_submitted_id = utt_id
            self._partial = None
            self._finals.append((utt_id, audio))
            self._cv.notify()

    def _worker_loop(self) -> None:
        """Transcribe jobs one at a time; finals always go before partials."""
        while True:
            with self._cv:
                while not (self._finals or self._partial or self._closing):
                    self._cv.wait()
                if self._finals:
                    kind = "final"
                    utt_id, audio = self._finals.popleft()
                elif self._partial is not None:
                    kind = "partial"
                    utt_id, audio = self._partial
                    self._partial = None
                else:
                    return  # closing and nothing left to do

            if kind == "partial" and utt_id <= self._final_submitted_id:
                continue  # that phrase already finished; the final text is coming
            try:
                model = self._model if kind == "final" else self._partial_model
                text = self._transcribe(model, audio, final=(kind == "final"))
                if not text:
                    continue
                if kind == "partial" and utt_id <= self._final_submitted_id:
                    continue
                callback = self.on_final if kind == "final" else self.on_partial
                if callback is not None:
                    callback(text, utt_id)
            except Exception:
                traceback.print_exc()

    # -------------------------------------------------------- transcription
    @staticmethod
    def _prepare(audio: np.ndarray) -> np.ndarray:
        """Remove DC offset and apply a gentle gain so quiet microphones still work."""
        audio = audio - float(np.mean(audio))
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-4:
            audio = audio * min(0.9 / peak, 8.0)  # never boost more than 8x
        return audio.astype(np.float32)

    def _transcribe(self, model: WhisperModel, audio: np.ndarray, final: bool) -> str:
        options = dict(
            language="bg",
            beam_size=5 if final else 1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=self.initial_prompt,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
        )
        if not final:
            options["temperature"] = 0.0  # no slow retries for live text
        if self.hotwords:
            options["hotwords"] = self.hotwords

        segments, _ = model.transcribe(self._prepare(audio), **options)
        parts = []
        for segment in segments:  # transcription happens while iterating
            text = segment.text.strip()
            if not text:
                continue
            if any(bad in text.lower() for bad in HALLUCINATION_SUBSTRINGS):
                continue
            parts.append(text)
        return " ".join(parts).strip()


# ---------------------------------------------------------------- demo / CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Bulgarian speech-to-text")
    parser.add_argument("--model", help="final model: small, medium, large-v3, large-v3-turbo (default: auto)")
    parser.add_argument("--partial-model", default="auto", help="faster model for live text; 'none' reuses --model")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="default: cuda if available, else cpu")
    parser.add_argument("--input-device", help="sounddevice input index or name")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Bulgarian text that biases style/vocabulary")
    parser.add_argument("--hotwords", help="words to favour, e.g. names or technical terms")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.list_devices:
        print(sd.query_devices())
        return

    input_device: Optional[Union[int, str]] = args.input_device
    if input_device is not None and input_device.isdigit():
        input_device = int(input_device)

    width = shutil.get_terminal_size((100, 20)).columns - 1

    def clear_line() -> None:
        sys.stdout.write("\r" + " " * width + "\r")

    def show_partial(text: str, utt_id: int) -> None:
        clear_line()
        sys.stdout.write("... " + text[-(width - 4):])
        sys.stdout.flush()

    def show_final(text: str, utt_id: int) -> None:
        clear_line()
        print(text, flush=True)

    transcriber = RealtimeTranscriber(
        model_size=args.model,
        partial_model_size=None if args.partial_model == "none" else args.partial_model,
        device=args.device,
        input_device=input_device,
        initial_prompt=args.prompt,
        hotwords=args.hotwords,
        on_partial=show_partial,
        on_final=show_final,
    )
    print(
        f"Loading models (final: {transcriber.model_size}, live: "
        f"{transcriber.partial_model_size or transcriber.model_size}, device: {transcriber.device}). "
        "The first run downloads them."
    )
    transcriber.start()
    print("Listening - stay quiet for half a second, then speak Bulgarian. Ctrl+C to stop.\n")
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        transcriber.stop()


if __name__ == "__main__":
    main()
