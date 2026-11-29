import threading
import time
from pathlib import Path

import cv2
from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from camera_test import Camera
from dataset_recorder import DatasetRecorder
from hand_tracker_test import HandTracker
from sign_translations import SIGN_TRANSLATIONS


class SpeechToTextWorker(QObject):
    transcription_ready = Signal(str)
    status_changed = Signal(str)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, stop_event):
        super().__init__()
        self._stop_event = stop_event

    @Slot()
    def run(self):
        try:
            try:
                import stt
            except (ImportError, OSError) as error:
                if not self._stop_event.is_set():
                    self.failed.emit(str(error))
                return

            try:
                self.status_changed.emit("Loading the Bulgarian speech model...")
                model = stt.WhisperModel(
                    "small",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4,
                )
                if self._stop_event.is_set():
                    return

                self.status_changed.emit("Listening for Bulgarian speech...")
                while not self._stop_event.is_set():
                    transcription = stt.speech_to_text(model=model)
                    if self._stop_event.is_set():
                        break
                    if transcription:
                        self.transcription_ready.emit(transcription)
            except (
                stt.sd.PortAudioError,
                OSError,
                RuntimeError,
                ValueError,
            ) as error:
                if not self._stop_event.is_set():
                    self.failed.emit(str(error))
        finally:
            self.finished.emit()


class RecorderWorker(QObject):
    frame_ready = Signal(QImage)
    mode_changed = Signal(str)
    mode_switch_failed = Signal(str)
    recognition_text = Signal(str)
    recognition_status = Signal(str)
    speech_text = Signal(str)
    speech_status = Signal(str)
    recording_started = Signal(str)
    recording_progress = Signal(int)
    recording_saved = Signal(str)
    operation_failed = Signal(str)
    ready = Signal()
    finished = Signal()

    RECOGNITION_MODE = "recognition"
    RECORDING_MODE = "recording"
    SPEECH_TO_TEXT_MODE = "speech_to_text"

    def __init__(self):
        super().__init__()
        self.camera = None
        self.tracker = None
        self.recorder = None
        self.recognizer = None
        self.speech = None
        self.timer = None
        self.current_mode = self.RECOGNITION_MODE
        self._recognition_error = None
        self._speech_error = None
        self._last_recognition_status = None
        self._stt_thread = None
        self._stt_worker = None
        self._stt_stop_event = None
        self._pending_mode = None
        self._stt_error = None
        self._closed = False
        self._resources_released = False

    @Slot()
    def initialize(self):
        """Open camera and tracker in the worker thread."""
        try:
            self.camera = Camera()
            self.camera.start()
            self.tracker = HandTracker()
            self.recorder = DatasetRecorder()
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self.operation_failed.emit(
                "Could not start the camera or hand tracker: {}".format(error)
            )
            self.shutdown()
            return

        self._load_recognizer()
        self._load_speech()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.process_frame)
        self.timer.start(30)
        self.ready.emit()
        self.mode_changed.emit(self.current_mode)
        self._update_recognition_status(False)

    def _load_recognizer(self):
        try:
            from sign_recognizer import SignRecognizer

            self.recognizer = SignRecognizer()
            self._recognition_error = None
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self.recognizer = None
            self._recognition_error = str(error)

    def _load_speech(self):
        try:
            from text_to_speech import TextToSpeech

            self.speech = TextToSpeech()
            self._speech_error = None
        except (ImportError, OSError, RuntimeError) as error:
            self.speech = None
            self._speech_error = str(error)

    @Slot(str)
    def switch_mode(self, mode):
        valid_modes = (
            self.SPEECH_TO_TEXT_MODE,
            self.RECOGNITION_MODE,
            self.RECORDING_MODE,
        )
        if mode not in valid_modes:
            self.mode_switch_failed.emit("Unknown application mode.")
            return

        if self._closed:
            return

        if mode == self.current_mode:
            if (
                mode == self.SPEECH_TO_TEXT_MODE
                and self._stt_thread is None
            ):
                self._start_speech_to_text()
            self.mode_changed.emit(mode)
            return

        if (
            self.current_mode == self.RECORDING_MODE
            and self.recorder.is_recording
        ):
            self.mode_switch_failed.emit(
                "Stop and save the active recording before switching modes."
            )
            return

        if (
            self.current_mode == self.SPEECH_TO_TEXT_MODE
            and self._stt_thread is not None
        ):
            self._pending_mode = mode
            self.speech_status.emit("Stopping speech-to-text...")
            if self._stt_stop_event is not None:
                self._stt_stop_event.set()
            return

        self._activate_mode(mode)

    def _activate_mode(self, mode):
        if mode == self.RECOGNITION_MODE:
            self._load_recognizer()
        else:
            # Do not carry a partial gesture across a mode change.
            self.recognizer = None

        self.current_mode = mode
        self._last_recognition_status = None
        self.mode_changed.emit(mode)

        if mode == self.RECOGNITION_MODE:
            self._update_recognition_status(False)
            self.speech_status.emit(
                "Paused while sign recognition is active."
            )
        elif mode == self.RECORDING_MODE:
            self.recognition_status.emit(
                "Sign recognition is inactive while recording."
            )
            self.speech_status.emit("Paused while recording is active.")
        else:
            self.recognition_status.emit(
                "Sign recognition is inactive in Speech-to-Text mode."
            )
            self._start_speech_to_text()

    def _start_speech_to_text(self):
        if self._stt_thread is not None or self._closed:
            return

        self._stt_error = None
        self._stt_stop_event = threading.Event()
        thread = QThread(self)
        worker = SpeechToTextWorker(self._stt_stop_event)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.transcription_ready.connect(self.speech_text.emit)
        worker.status_changed.connect(self.speech_status.emit)
        worker.failed.connect(self._on_speech_to_text_failed)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._on_speech_to_text_finished)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)

        self._stt_thread = thread
        self._stt_worker = worker
        thread.start()

    @Slot(str)
    def _on_speech_to_text_failed(self, message):
        self._stt_error = message
        self.operation_failed.emit(
            "Speech-to-text failed: {}".format(message)
        )

    @Slot()
    def _on_speech_to_text_finished(self):
        self._stt_thread = None
        self._stt_worker = None
        self._stt_stop_event = None

        if self._closed:
            self._release_resources()
            return

        pending_mode = self._pending_mode
        self._pending_mode = None
        if pending_mode is not None:
            self._activate_mode(pending_mode)
        elif self.current_mode == self.SPEECH_TO_TEXT_MODE:
            if self._stt_error is None:
                self.speech_status.emit(
                    "Speech-to-text stopped. Press 1 to restart."
                )

    @Slot(str)
    def start_recording(self, label):
        if self.recorder is None or self.current_mode != self.RECORDING_MODE:
            return

        try:
            self.recorder.start_recording(label)
        except (RuntimeError, ValueError) as error:
            self.operation_failed.emit(str(error))
            return

        self.recording_started.emit(label)

    @Slot()
    def stop_recording(self):
        if self.recorder is None or self.current_mode != self.RECORDING_MODE:
            return

        try:
            saved_path = self.recorder.stop_recording()
        except (OSError, RuntimeError, ValueError) as error:
            self.operation_failed.emit(
                "Could not save the sample: {}".format(error)
            )
            return

        self.recording_saved.emit(str(saved_path))

    @Slot()
    def process_frame(self):
        if self.camera is None or self.tracker is None or self.recorder is None:
            return

        try:
            success, frame = self.camera.read()
            if not success:
                self.shutdown()
                self.operation_failed.emit("Failed to capture a camera frame.")
                return

            # Keep the same mirrored preview used by the existing main loop.
            frame = cv2.flip(frame, 1)
            if self.current_mode != self.SPEECH_TO_TEXT_MODE:
                timestamp_ms = time.perf_counter_ns() // 1_000_000
                frame, result = self.tracker.track(frame, timestamp_ms)

                if self.current_mode == self.RECOGNITION_MODE:
                    if self.recognizer is not None:
                        recognized_sign = self.recognizer.update(
                            result, timestamp_ms
                        )
                        if recognized_sign is not None:
                            bulgarian_text = SIGN_TRANSLATIONS.get(
                                recognized_sign
                            )
                            if bulgarian_text is not None:
                                self.recognition_text.emit(bulgarian_text)
                                if self.speech is not None:
                                    try:
                                        self.speech.speak(bulgarian_text)
                                    except (RuntimeError, TypeError) as error:
                                        self.operation_failed.emit(
                                            "Could not queue speech: {}".format(
                                                error
                                            )
                                        )
                    self._update_recognition_status(
                        bool(getattr(result, "hand_landmarks", None))
                    )
                elif self.recorder.is_recording:
                    self.recorder.add_frame(result, timestamp_ms)
                    if self.recorder.frame_count % 10 == 0:
                        self.recording_progress.emit(
                            self.recorder.frame_count
                        )

            # Copy the image so it remains valid after this frame is reused.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width, _ = rgb_frame.shape
            image = QImage(
                rgb_frame.data,
                width,
                height,
                rgb_frame.strides[0],
                QImage.Format.Format_RGB888,
            ).copy()
            self.frame_ready.emit(image)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self.shutdown()
            self.operation_failed.emit(
                "Camera or hand tracking stopped: {}".format(error)
            )

    def _update_recognition_status(self, hands_detected):
        if self.recognizer is None:
            status = "Recognition unavailable: {}".format(
                self._recognition_error or "the trained model could not be loaded."
            )
        elif hands_detected:
            status = "Hands detected"
        else:
            status = "Waiting for a sign"

        if self._speech_error:
            status += " | Speech unavailable"

        if status != self._last_recognition_status:
            self._last_recognition_status = status
            self.recognition_status.emit(status)

    @Slot()
    def shutdown(self):
        if self._closed:
            return
        self._closed = True

        if self.timer is not None:
            self.timer.stop()

        if self._stt_stop_event is not None:
            self._stt_stop_event.set()
            return

        self._release_resources()

    def _release_resources(self):
        if self._resources_released:
            return
        self._resources_released = True

        # Match the existing app's behavior by saving an active sample on exit.
        if self.recorder is not None and self.recorder.is_recording:
            try:
                saved_path = self.recorder.stop_recording()
                self.recording_saved.emit(str(saved_path))
            except (OSError, RuntimeError, ValueError) as error:
                self.operation_failed.emit(
                    "Could not save the active sample: {}".format(error)
                )

        if self.tracker is not None:
            try:
                self.tracker.close()
            except (RuntimeError, cv2.error) as error:
                self.operation_failed.emit(
                    "Could not close the hand tracker: {}".format(error)
                )

        if self.camera is not None:
            try:
                self.camera.stop()
            except (RuntimeError, cv2.error) as error:
                self.operation_failed.emit(
                    "Could not release the camera: {}".format(error)
                )

        if self.speech is not None:
            try:
                threading.Thread(
                    target=self.speech.close,
                    name="Bulgarian-TTS-shutdown",
                    daemon=True,
                ).start()
            except RuntimeError as error:
                self.operation_failed.emit(
                    "Could not stop speech output: {}".format(error)
                )

        self.finished.emit()


class RecorderWindow(QMainWindow):
    MODE_SPEECH_TO_TEXT = RecorderWorker.SPEECH_TO_TEXT_MODE
    MODE_RECOGNITION = RecorderWorker.RECOGNITION_MODE
    MODE_RECORDING = RecorderWorker.RECORDING_MODE

    mode_requested = Signal(str)
    start_recording_requested = Signal(str)
    stop_recording_requested = Signal()
    shutdown_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bulgarian Sign & Speech")
        self.setFixedSize(1024, 640)

        self._latest_frame = None
        self._recording = False
        self._worker_ready = False
        self._active_label = ""
        self._mode = self.MODE_RECOGNITION
        self._mode_switch_pending = False
        self._closing = False

        self.preview = QLabel("Starting camera...")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(320, 240)
        self.preview.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.preview.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.preview.setObjectName("cameraPreview")

        camera_panel = QFrame()
        camera_panel.setObjectName("panel")
        camera_layout = QVBoxLayout(camera_panel)
        camera_layout.setContentsMargins(14, 12, 14, 12)
        camera_layout.setSpacing(8)
        camera_title = QLabel("CAMERA")
        camera_title.setObjectName("panelTitle")
        camera_layout.addWidget(camera_title)
        camera_layout.addWidget(self.preview, 1)
        camera_panel.setFixedHeight(294)

        self.recognized_text_label = QLabel(" ")
        self.recognized_text_label.setObjectName("recognizedText")
        self.recognized_text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.recognized_text_label.setWordWrap(True)
        self.recognized_text_label.setMinimumHeight(92)
        self._recognition_clear_timer = QTimer(self)
        self._recognition_clear_timer.setSingleShot(True)
        self._recognition_clear_timer.setInterval(3000)
        self._recognition_clear_timer.timeout.connect(
            self.clear_recognized_text
        )

        self.recognition_status_label = QLabel(
            "Starting camera and hand tracker..."
        )
        self.recognition_status_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.recognition_status_label.setWordWrap(True)

        recognition_panel = QWidget()
        recognition_layout = QVBoxLayout(recognition_panel)
        recognition_layout.setContentsMargins(8, 12, 8, 8)
        recognition_layout.setSpacing(8)
        recognition_layout.addStretch(1)
        recognition_layout.addWidget(self.recognized_text_label)
        recognition_layout.addWidget(self.recognition_status_label)
        recognition_layout.addStretch(1)

        self.label_input = QLineEdit()
        self.label_input.setPlaceholderText("Enter a sign label (for example: hello)")
        self.label_input.installEventFilter(self)

        self.record_button = QPushButton("Record")
        self.record_button.setEnabled(False)
        self.record_button.setMinimumWidth(180)
        self.record_button.clicked.connect(self.toggle_recording)

        self.status_label = QLabel("Starting camera and hand tracker...")
        self.status_label.setWordWrap(True)

        recording_panel = QWidget()
        recording_layout = QVBoxLayout(recording_panel)
        recording_layout.setContentsMargins(16, 20, 16, 12)
        recording_layout.setSpacing(12)
        recording_layout.addStretch(1)
        recording_layout.addWidget(self.label_input)
        recording_layout.addWidget(
            self.record_button, alignment=Qt.AlignmentFlag.AlignHCenter
        )
        recording_layout.addWidget(self.status_label)
        recording_layout.addStretch(1)

        self.mode_pages = QStackedWidget()
        self.mode_pages.addWidget(recognition_panel)
        self.mode_pages.addWidget(recording_panel)
        self.mode_pages.setCurrentIndex(0)

        self.active_mode_label = QLabel("ACTIVE · SIGN RECOGNITION")
        self.active_mode_label.setObjectName("activeMode")
        self.active_mode_label.setAlignment(Qt.AlignmentFlag.AlignRight)

        output_panel = QFrame()
        output_panel.setObjectName("panel")
        output_layout = QVBoxLayout(output_panel)
        output_layout.setContentsMargins(16, 12, 16, 12)
        output_layout.setSpacing(8)

        output_header = QHBoxLayout()
        output_title = QLabel("RECOGNIZED WORDS · TEXT-TO-SPEECH")
        output_title.setObjectName("panelTitle")
        output_header.addWidget(output_title)
        output_header.addStretch(1)
        output_header.addWidget(self.active_mode_label)
        output_layout.addLayout(output_header)

        self._mode_buttons = {}
        self._mode_button_group = QButtonGroup(self)
        self._mode_button_group.setExclusive(True)
        mode_button_layout = QHBoxLayout()
        mode_button_layout.setSpacing(6)
        for label, mode in (
            ("1  Speech-to-Text", self.MODE_SPEECH_TO_TEXT),
            ("2  Sign Recognition", self.MODE_RECOGNITION),
            ("R  Recording", self.MODE_RECORDING),
        ):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setFixedHeight(34)
            button.setEnabled(False)
            self._mode_button_group.addButton(button)
            self._mode_buttons[mode] = button
            button.clicked.connect(
                lambda checked=False, selected_mode=mode:
                    self.request_mode(selected_mode)
            )
            mode_button_layout.addWidget(button)
        self._mode_buttons[self.MODE_RECOGNITION].setChecked(True)
        output_layout.addLayout(mode_button_layout)
        output_layout.addWidget(self.mode_pages, 1)
        output_panel.setFixedHeight(294)

        self.speech_status_label = QLabel(
            "Paused — select Speech-to-Text mode to listen."
        )
        self.speech_status_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.speech_status_label.setObjectName("subtleText")

        self.transcription_label = QLabel(
            "Bulgarian transcription will appear here."
        )
        self.transcription_label.setObjectName("transcriptionText")
        self.transcription_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.transcription_label.setWordWrap(True)
        self.transcription_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        speech_panel = QFrame()
        speech_panel.setObjectName("panel")
        speech_layout = QVBoxLayout(speech_panel)
        speech_layout.setContentsMargins(18, 14, 18, 14)
        speech_layout.setSpacing(10)
        speech_header = QHBoxLayout()
        speech_title = QLabel("SPEECH-TO-TEXT · BULGARIAN")
        speech_title.setObjectName("panelTitle")
        speech_header.addWidget(speech_title)
        speech_header.addStretch(1)
        speech_header.addWidget(self.speech_status_label)
        speech_layout.addLayout(speech_header)
        speech_layout.addWidget(self.transcription_label, 1)
        speech_panel.setFixedHeight(302)

        central_widget = QWidget()
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        top_row = QHBoxLayout()
        top_row.setSpacing(10)
        top_row.addWidget(camera_panel, 4)
        top_row.addWidget(output_panel, 6)
        layout.addLayout(top_row)
        layout.addWidget(speech_panel)
        self.setCentralWidget(central_widget)
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #11151b;
                color: #edf2f7;
                font-family: "Segoe UI";
            }
            QFrame#panel {
                background-color: #1b222b;
                border: 1px solid #313b48;
                border-radius: 10px;
            }
            QLabel#panelTitle {
                color: #aab6c5;
                font-size: 12px;
                font-weight: 700;
                background: transparent;
            }
            QLabel#activeMode {
                color: #73d6c3;
                font-size: 11px;
                font-weight: 700;
                background: transparent;
            }
            QLabel#recognizedText {
                color: #ffffff;
                font-size: 34px;
                font-weight: 700;
                background: transparent;
            }
            QLabel#transcriptionText {
                color: #f5f7fa;
                font-size: 28px;
                background: transparent;
            }
            QLabel#subtleText {
                color: #91a0b2;
                font-size: 11px;
                background: transparent;
            }
            QLabel#cameraPreview {
                background-color: #080a0d;
                color: #cbd4df;
                border-radius: 6px;
            }
            QLineEdit {
                background-color: #111820;
                border: 1px solid #394656;
                border-radius: 6px;
                padding: 12px;
                color: #f5f7fa;
                font-size: 16px;
            }
            QPushButton {
                background-color: #2a3746;
                border: none;
                border-radius: 6px;
                padding: 7px 12px;
                color: #e8eef5;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #394a5d; }
            QPushButton:checked {
                background-color: #69cbb8;
                color: #10211f;
            }
            QPushButton:disabled {
                background-color: #303740;
                color: #808a96;
            }
            QLineEdit:focus { border: 1px solid #69cbb8; }
            """
        )

        self._mode_shortcuts = []
        for key, mode in (
            (Qt.Key.Key_1, self.MODE_SPEECH_TO_TEXT),
            (Qt.Key.Key_2, self.MODE_RECOGNITION),
            (Qt.Key.Key_R, self.MODE_RECORDING),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(
                lambda selected_mode=mode: self.request_mode(selected_mode)
            )
            self._mode_shortcuts.append(shortcut)

        self._thread = QThread(self)
        self._worker = RecorderWorker()
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.initialize)
        self.mode_requested.connect(self._worker.switch_mode)
        self.start_recording_requested.connect(self._worker.start_recording)
        self.stop_recording_requested.connect(self._worker.stop_recording)
        self.shutdown_requested.connect(self._worker.shutdown)
        self._worker.frame_ready.connect(self.show_frame)
        self._worker.mode_changed.connect(self.on_mode_changed)
        self._worker.mode_switch_failed.connect(self.on_mode_switch_failed)
        self._worker.recognition_text.connect(self.on_recognition_text)
        self._worker.recognition_status.connect(self.on_recognition_status)
        self._worker.speech_text.connect(self.on_speech_text)
        self._worker.speech_status.connect(self.on_speech_status)
        self._worker.recording_started.connect(self.on_recording_started)
        self._worker.recording_progress.connect(self.on_recording_progress)
        self._worker.recording_saved.connect(self.on_recording_saved)
        self._worker.operation_failed.connect(self.on_operation_failed)
        self._worker.ready.connect(self.on_worker_ready)
        self._worker.finished.connect(
            self._thread.quit, Qt.ConnectionType.DirectConnection
        )
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self.on_worker_finished)
        self._update_mode_shortcuts()
        self._thread.start()

    def eventFilter(self, watched, event):
        if watched is self.label_input:
            if event.type() == QEvent.Type.FocusIn:
                self._update_mode_shortcuts()
            elif event.type() == QEvent.Type.FocusOut:
                self._update_mode_shortcuts()
        return super().eventFilter(watched, event)

    def _update_mode_shortcuts(self):
        enabled = (
            self._worker_ready
            and not self._mode_switch_pending
            and not self._closing
            and self.focusWidget() is not self.label_input
        )
        for shortcut in self._mode_shortcuts:
            shortcut.setEnabled(enabled)

    @Slot()
    def toggle_mode(self):
        self.request_mode(self.MODE_RECORDING)

    @Slot(str)
    def request_mode(self, requested_mode):
        if (
            not self._worker_ready
            or self._mode_switch_pending
            or self._closing
        ):
            return
        if (
            requested_mode == self._mode
            and requested_mode != self.MODE_SPEECH_TO_TEXT
        ):
            return
        if (
            self._mode == self.MODE_RECORDING
            and self._recording
            and requested_mode != self.MODE_RECORDING
        ):
            self._mode_buttons[self._mode].setChecked(True)
            self.status_label.setText(
                "Stop & Save the active sample before switching modes."
            )
            return

        self._mode_switch_pending = True
        self._update_mode_shortcuts()
        for button in self._mode_buttons.values():
            button.setEnabled(False)
        self.record_button.setEnabled(False)
        self.active_mode_label.setText(
            "SWITCHING TO · {}".format(self._mode_display_name(requested_mode))
        )
        self.mode_requested.emit(requested_mode)

    @staticmethod
    def _mode_display_name(mode):
        return {
            RecorderWorker.SPEECH_TO_TEXT_MODE: "SPEECH-TO-TEXT",
            RecorderWorker.RECOGNITION_MODE: "SIGN RECOGNITION",
            RecorderWorker.RECORDING_MODE: "RECORDING",
        }.get(mode, "UNKNOWN MODE")

    @Slot(str)
    def on_mode_changed(self, mode):
        self._mode = mode
        self._mode_switch_pending = False
        if mode != self.MODE_RECOGNITION:
            self._recognition_clear_timer.stop()
            self.recognized_text_label.clear()
        self.mode_pages.setCurrentIndex(1 if mode == self.MODE_RECORDING else 0)
        self.active_mode_label.setText(
            "ACTIVE · {}".format(self._mode_display_name(mode))
        )
        self._mode_buttons[mode].setChecked(True)
        for button in self._mode_buttons.values():
            button.setEnabled(self._worker_ready)
        self._update_mode_shortcuts()
        self.preview.setFocus(Qt.FocusReason.OtherFocusReason)

        if mode == self.MODE_RECORDING and not self._recording:
            self.status_label.setText(
                "Idle. Enter a sign label, then select Record."
            )
            self.record_button.setText("Record")
            self.record_button.setEnabled(self._worker_ready)
        elif mode == self.MODE_SPEECH_TO_TEXT:
            self.recognition_status_label.setText(
                "Sign recognition is inactive in this mode."
            )
        elif mode == self.MODE_RECOGNITION:
            self.speech_status_label.setText(
                "Paused while sign recognition is active."
            )
        else:
            self.speech_status_label.setText(
                "Paused while recording is active."
            )

    @Slot(str)
    def on_mode_switch_failed(self, message):
        self._mode_switch_pending = False
        self.active_mode_label.setText(
            "ACTIVE · {}".format(self._mode_display_name(self._mode))
        )
        self._mode_buttons[self._mode].setChecked(True)
        for button in self._mode_buttons.values():
            button.setEnabled(self._worker_ready)
        self._update_mode_shortcuts()
        self.record_button.setEnabled(
            self._worker_ready and self._mode == self.MODE_RECORDING
        )
        if self._mode == self.MODE_RECORDING:
            self.status_label.setText("Could not switch modes: {}".format(message))
        elif self._mode == self.MODE_SPEECH_TO_TEXT:
            self.speech_status_label.setText(
                "Could not switch modes: {}".format(message)
            )
        else:
            self.recognition_status_label.setText(
                "Could not switch modes: {}".format(message)
            )

    @Slot(str)
    def on_recognition_text(self, text):
        if self._mode != self.MODE_RECOGNITION:
            return

        self.recognized_text_label.setText(text)
        self._recognition_clear_timer.stop()
        self._recognition_clear_timer.start()

    @Slot()
    def clear_recognized_text(self):
        if self._mode == self.MODE_RECOGNITION:
            self.recognized_text_label.clear()

    @Slot(str)
    def on_recognition_status(self, status):
        self.recognition_status_label.setText(status)

    @Slot(str)
    def on_speech_text(self, text):
        if self._mode == self.MODE_SPEECH_TO_TEXT and text:
            self.transcription_label.setText(text)

    @Slot(str)
    def on_speech_status(self, status):
        if self._mode == self.MODE_SPEECH_TO_TEXT or status.startswith("Paused"):
            self.speech_status_label.setText(status)

    @Slot()
    def toggle_recording(self):
        if (
            not self._worker_ready
            or self._mode != self.MODE_RECORDING
            or self._mode_switch_pending
        ):
            return

        if self._recording:
            self.record_button.setEnabled(False)
            self.status_label.setText("Saving sample...")
            self.stop_recording_requested.emit()
            return

        label = self.label_input.text().strip()
        if not label:
            self.status_label.setText("Enter a sign label before recording.")
            return

        self.record_button.setEnabled(False)
        self.status_label.setText("Starting recording for '{}'...".format(label))
        self.start_recording_requested.emit(label)

    @Slot()
    def on_worker_ready(self):
        self._worker_ready = True
        for button in self._mode_buttons.values():
            button.setEnabled(True)
        self._update_mode_shortcuts()
        if self._mode == self.MODE_RECOGNITION:
            self.recognition_status_label.setText(
                "Waiting for a sign."
            )
        elif self._mode == self.MODE_RECORDING:
            self.record_button.setEnabled(True)
            self.status_label.setText("Idle. Enter a sign label to begin.")

    @Slot(QImage)
    def show_frame(self, image):
        self._latest_frame = image
        self._update_preview()

    def _update_preview(self):
        if self._latest_frame is None:
            return

        pixmap = QPixmap.fromImage(self._latest_frame)
        target_size = self.preview.contentsRect().size()
        if target_size.width() <= 0 or target_size.height() <= 0:
            return
        pixmap = pixmap.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview.setPixmap(pixmap)

    @Slot(str)
    def on_recording_started(self, label):
        self._recording = True
        self._active_label = label
        self.label_input.setEnabled(False)
        self.record_button.setText("Stop & Save")
        self.record_button.setEnabled(True)
        self.status_label.setText("Recording: {}".format(label))

    @Slot(int)
    def on_recording_progress(self, frame_count):
        if self._recording:
            self.status_label.setText(
                "Recording: {} ({} frames)".format(
                    self._active_label, frame_count
                )
            )

    @Slot(str)
    def on_recording_saved(self, saved_path):
        self._recording = False
        self._active_label = ""
        self.label_input.setEnabled(True)
        self.label_input.clear()
        self.record_button.setText("Record")
        self.record_button.setEnabled(
            self._worker_ready and self._mode == self.MODE_RECORDING
        )
        path = Path(saved_path)
        self.status_label.setText(
            "Sample saved: {}/{}".format(path.parent.name, path.name)
        )

    @Slot(str)
    def on_operation_failed(self, message):
        if self._mode == self.MODE_RECORDING:
            self.status_label.setText("Error: {}".format(message))
            self.label_input.setEnabled(not self._recording)
            self.record_button.setText(
                "Stop & Save" if self._recording else "Record"
            )
            self.record_button.setEnabled(self._worker_ready)
        elif self._mode == self.MODE_SPEECH_TO_TEXT:
            self.speech_status_label.setText("Error: {}".format(message))
        else:
            self.recognition_status_label.setText("Error: {}".format(message))

    @Slot()
    def on_worker_finished(self):
        self._worker_ready = False
        self.record_button.setEnabled(False)
        for button in self._mode_buttons.values():
            button.setEnabled(False)
        self._update_mode_shortcuts()
        if self._closing:
            self.close()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_preview()

    def closeEvent(self, event):
        self._recognition_clear_timer.stop()
        if self._thread.isRunning():
            event.ignore()
            if not self._closing:
                self._closing = True
                self.record_button.setEnabled(False)
                self.active_mode_label.setText("CLOSING...")
                for button in self._mode_buttons.values():
                    button.setEnabled(False)
                self._update_mode_shortcuts()
                self.shutdown_requested.emit()
            return
        event.accept()


def run_recorder_ui():
    application = QApplication.instance() or QApplication([])
    window = RecorderWindow()
    window.show()
    return application.exec()
