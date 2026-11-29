import asyncio
import ctypes
import logging
import os
from pathlib import Path
import queue
import tempfile
import threading
import uuid
import wave


PROJECT_DIRECTORY = Path(__file__).resolve().parent
PIPER_MODEL_PATH = (
    PROJECT_DIRECTORY / "models" / "piper" / "bg_BG-dimitar-medium.onnx"
)
PIPER_CONFIG_PATH = (
    PROJECT_DIRECTORY / "models" / "piper" / "bg_BG-dimitar-medium.onnx.json"
)
VOICE = "bg-BG-KalinaNeural"
CONNECT_TIMEOUT_SECONDS = 10
RECEIVE_TIMEOUT_SECONDS = 30

logger = logging.getLogger(__name__)


class TextToSpeech:
    """Generate and play Bulgarian speech on a background worker."""

    def __init__(self):
        self._text_queue = queue.Queue()
        self._scheduled_texts = set()
        self._lock = threading.Lock()
        self._closed = False
        self._worker = threading.Thread(
            target=self._run_worker,
            name="Bulgarian-TTS",
            daemon=True,
        )
        self._worker.start()

    def speak(self, text):
        """Queue Bulgarian text for speech without blocking the caller."""
        if not isinstance(text, str):
            raise TypeError("Speech text must be a string.")

        text = text.strip()
        if not text:
            return False

        with self._lock:
            if self._closed:
                raise RuntimeError("TextToSpeech has already been closed.")
            if text in self._scheduled_texts:
                return False

            # Keep duplicate requests out while text is queued or being spoken.
            self._scheduled_texts.add(text)
            self._text_queue.put(text)
        return True

    def close(self):
        """Finish queued speech and stop the background worker."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._text_queue.put(None)

        if threading.current_thread() is not self._worker:
            self._worker.join()

    def _run_worker(self):
        voice = None
        try:
            from piper import PiperVoice

            voice = PiperVoice.load(
                PIPER_MODEL_PATH,
                config_path=PIPER_CONFIG_PATH,
            )
            logger.info("Loaded Piper voice model from %s", PIPER_MODEL_PATH)
        except Exception:
            logger.exception(
                "Could not load the Piper voice model; Edge TTS will be used."
            )

        while True:
            text = self._text_queue.get()
            try:
                if text is None:
                    return

                with tempfile.TemporaryDirectory(prefix="bulgarian_tts_") as folder:
                    folder_path = Path(folder)
                    if voice is None:
                        self._generate_and_play_with_edge(text, folder_path)
                    else:
                        audio_path = folder_path / "speech.wav"
                        try:
                            self._generate_piper_audio(voice, text, audio_path)
                        except Exception:
                            logger.exception(
                                "Piper audio generation failed; using Edge TTS."
                            )
                            self._generate_and_play_with_edge(text, folder_path)
                        else:
                            self._play_wav(audio_path)
            except Exception:
                # Keep the worker alive so a temporary network or playback error
                # does not prevent later recognized signs from being spoken.
                logger.exception("Could not generate or play Bulgarian speech.")
            finally:
                if text is not None:
                    with self._lock:
                        self._scheduled_texts.discard(text)
                self._text_queue.task_done()

    @staticmethod
    def _generate_piper_audio(voice, text, audio_path):
        """Create a WAV file with the loaded Piper voice."""
        with wave.open(str(audio_path), "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

    @staticmethod
    def _generate_and_play_with_edge(text, folder_path):
        """Use the existing Edge TTS implementation as a fallback."""
        audio_path = folder_path / "speech.mp3"
        asyncio.run(TextToSpeech._generate_edge_audio(text, audio_path))
        TextToSpeech._play_mp3(audio_path)

    @staticmethod
    async def _generate_edge_audio(text, audio_path):
        """Generate MP3 speech with Edge TTS for the Piper fallback."""
        import edge_tts

        communicator = edge_tts.Communicate(
            text,
            VOICE,
            connect_timeout=CONNECT_TIMEOUT_SECONDS,
            receive_timeout=RECEIVE_TIMEOUT_SECONDS,
        )
        await communicator.save(str(audio_path))

    @staticmethod
    def _play_mp3(audio_path):
        """Play an MP3 with Windows' built-in MCI player."""
        TextToSpeech._play_audio(audio_path, "mpegvideo")

    @staticmethod
    def _play_wav(audio_path):
        """Play a WAV file with Windows' built-in MCI player."""
        TextToSpeech._play_audio(audio_path, "waveaudio")

    @staticmethod
    def _play_audio(audio_path, media_type):
        """Play an audio file through MCI and wait for completion."""
        if os.name != "nt":
            raise OSError("MP3 playback through Windows MCI is only available on Windows.")

        winmm = ctypes.WinDLL("winmm")
        send_command = winmm.mciSendStringW
        send_command.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint,
            ctypes.c_void_p,
        ]
        send_command.restype = ctypes.c_uint

        get_error = winmm.mciGetErrorStringW
        get_error.argtypes = [ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_uint]
        get_error.restype = ctypes.c_int

        alias = "bsl_tts_" + uuid.uuid4().hex

        def send(command):
            error_code = send_command(command, None, 0, None)
            if error_code:
                error_message = ctypes.create_unicode_buffer(256)
                get_error(error_code, error_message, len(error_message))
                raise RuntimeError(
                    "Windows audio playback failed: {}".format(
                        error_message.value or error_code
                    )
                )

        send('open "{}" type {} alias {}'.format(audio_path, media_type, alias))
        try:
            # "wait" keeps playback in this worker, never in the camera loop.
            send("play {} wait".format(alias))
        finally:
            send("close {}".format(alias))


if __name__ == "__main__":
    speech = TextToSpeech()
    try:
        speech.speak("Благодаря")
    finally:
        speech.close()
