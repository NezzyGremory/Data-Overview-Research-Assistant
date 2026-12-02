"""Accessibility preferences and system text-to-speech support."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import sys
import weakref

from shiboken6 import isValid as is_qt_object_valid

from PySide6.QtCore import (
    QEvent,
    QObject,
    QProcess,
    QSettings,
    QSignalBlocker,
    QStandardPaths,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from app.ui.scale import ui_px

try:
    from PySide6.QtTextToSpeech import QTextToSpeech
except ImportError:
    QTextToSpeech = None


TTS_HOVER_ENABLED_KEY = "accessibility/tts_hover_enabled"
TTS_VOICE_KEY = "accessibility/tts_voice"
TTS_RATE_LEVEL_KEY = "accessibility/tts_rate_level"
_DEFAULT_TTS_RATE_LEVEL = 7
_MAX_SPEECH_LENGTH = 240
_WINDOWS_SAPI_WORKER_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
try {
    $voice = New-Object -ComObject SAPI.SpVoice
    $voices = $voice.GetVoices()
    if ($voices.Count -eq 0) { exit 3 }
    $selected = $null
    for ($i = 0; $i -lt $voices.Count; $i++) {
        $candidate = $voices.Item($i)
        try {
            $language = $candidate.GetAttribute('Language')
            foreach ($item in ($language -split ';')) {
                $lcid = [Convert]::ToInt32($item, 16)
                $culture = [Globalization.CultureInfo]::GetCultureInfo($lcid)
                if ($culture.TwoLetterISOLanguageName -eq 'id') {
                    $selected = $candidate
                    break
                }
            }
        } catch {}
        if ($null -ne $selected) { break }
    }
    if ($null -ne $selected) { $voice.Voice = $selected }
    while (($line = [Console]::In.ReadLine()) -ne $null) {
        try {
            $request = ConvertFrom-Json -InputObject $line
            if ($request.quit) { break }
            if ($request.stop) {
                [void]$voice.Speak('', 2)
                continue
            }
            if ($request.text) {
                $voice.Rate = [int]$request.rate
                $bytes = [Convert]::FromBase64String([string]$request.text)
                $text = [Text.Encoding]::UTF8.GetString($bytes)
                [void]$voice.Speak($text, 3)
            }
        } catch {
            [Console]::Error.WriteLine($_.Exception.Message)
        }
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""


class AccessibilitySpeechController(QObject):
    status_changed = Signal(str)
    voices_changed = Signal()

    def __init__(self, parent: QWidget, settings: QSettings):
        super().__init__(parent)
        self._settings = settings
        self._application = QApplication.instance()
        self._speech = None
        self._windows_sapi_program = self._find_windows_sapi_host()
        self._windows_speech_process = None
        self._windows_speech_pending = None
        self._voices = []
        self._voice_keys = ()
        self._applied_voice_key = None
        self._applied_rate = None
        self._pending_widget = None
        self._pending_text = ""
        self._pending_key = None
        self._last_target_widget = None
        self._last_target_key = None
        self._tracked_views = {}
        self._enabled = settings.value(TTS_HOVER_ENABLED_KEY, False, type=bool)
        self._status_text = "Pembacaan otomatis nonaktif."
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(700)
        self._hover_timer.timeout.connect(self._speak_pending)

        if self._application is not None:
            self._application.installEventFilter(self)
            self._application.aboutToQuit.connect(self._stop_windows_speech)
        if self._enabled:
            self._ensure_engine()

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def status_text(self) -> str:
        return self._status_text

    @property
    def can_speak(self) -> bool:
        if self._speech is not None and self._voices:
            try:
                if self._speech.state() != QTextToSpeech.State.Error:
                    return True
            except Exception:
                pass
        return bool(self._windows_sapi_program)

    @property
    def uses_windows_sapi_fallback(self) -> bool:
        return bool(self._windows_sapi_program and not self._voices)

    @staticmethod
    def _find_windows_sapi_host() -> str:
        if sys.platform != "win32":
            return ""
        for executable in ("powershell.exe", "pwsh.exe"):
            path = QStandardPaths.findExecutable(executable)
            if path:
                return path
        windows_dir = os.environ.get("WINDIR", r"C:\Windows")
        legacy_host = os.path.join(
            windows_dir, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
        )
        return legacy_host if os.path.isfile(legacy_host) else ""

    @property
    def voice_options(self) -> list[tuple[str, str]]:
        if not self._voices:
            return []
        options = [("auto", "Otomatis: Bahasa Indonesia")]
        options.extend(
            (
                self._voice_key(voice),
                f"{voice.name()} ({voice.locale().name()})",
            )
            for voice in self._voices
        )
        return options

    @property
    def selected_voice_key(self) -> str:
        return self._settings.value(TTS_VOICE_KEY, "auto", type=str)

    @property
    def rate_level(self) -> int:
        return max(
            0,
            min(10, self._settings.value(
                TTS_RATE_LEVEL_KEY, _DEFAULT_TTS_RATE_LEVEL, type=int
            )),
        )

    def load_voice_options(self) -> None:
        self._ensure_engine()
        self._refresh_status()

    def set_voice(self, voice_key: str) -> None:
        if voice_key != "auto" and not any(
            self._voice_key(voice) == voice_key for voice in self._voices
        ):
            self._ensure_engine()
        if voice_key != "auto" and not any(
            self._voice_key(voice) == voice_key for voice in self._voices
        ):
            return
        self._settings.setValue(TTS_VOICE_KEY, voice_key or "auto")
        self._settings.sync()
        self._refresh_status()

    def set_rate_level(self, level: int) -> None:
        level = max(0, min(10, int(level)))
        self._settings.setValue(TTS_RATE_LEVEL_KEY, level)
        self._settings.sync()
        if self._speech is not None and self._voices:
            rate = self._rate_for_level(level)
            self._speech.setRate(rate)
            self._applied_rate = rate

    def preview_voice(self) -> None:
        self._ensure_engine()
        if not self.can_speak:
            return
        try:
            self._stop_active_speech()
            self._speak_text("Halo. Ini contoh suara dan kecepatan baca yang dipilih.")
        except Exception:
            self._set_status("Pratinjau suara gagal. Periksa suara text-to-speech di sistem.")

    def set_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._enabled == enabled:
            return
        self._enabled = enabled
        self._settings.setValue(TTS_HOVER_ENABLED_KEY, enabled)
        self._settings.sync()
        if enabled:
            self._ensure_engine()
            if not self.can_speak:
                return
        else:
            self._hover_timer.stop()
            self._pending_widget = None
            self._pending_text = ""
            self._pending_key = None
            self._last_target_widget = None
            self._last_target_key = None
            self._restore_all_item_view_tracking()
            self._stop_active_speech()
            self._stop_windows_speech()
            self._set_status("Pembacaan otomatis nonaktif.")

    def eventFilter(self, watched, event):
        if (
            not self._enabled
            or not self.can_speak
            or not isinstance(watched, QWidget)
        ):
            return False

        item_view = self._item_view_for(watched)
        if event.type() == QEvent.Type.Enter:
            if item_view is not None and watched in (item_view, item_view.viewport()):
                self._enable_item_view_tracking(item_view)
                self._queue_item_view_speech(item_view, item_view.viewport().mapFromGlobal(QCursor.pos()))
            else:
                text = self._speech_text(watched)
                if text:
                    self._queue_speech(watched, text)
        elif event.type() == QEvent.Type.MouseMove and item_view is not None:
            if watched is item_view.viewport():
                self._queue_item_view_speech(item_view, event.position().toPoint())
        elif event.type() == QEvent.Type.Leave:
            pending_widget = self._pending_widget() if self._pending_widget else None
            if pending_widget is watched or pending_widget is item_view:
                self._hover_timer.stop()
                self._pending_widget = None
                self._pending_text = ""
                self._pending_key = None
            last_target_widget = (
                self._last_target_widget() if self._last_target_widget else None
            )
            if last_target_widget is watched or last_target_widget is item_view:
                self._last_target_widget = None
                self._last_target_key = None
            if item_view is not None and watched is item_view.viewport():
                self._restore_item_view_tracking(item_view)
        return False

    def _ensure_engine(self) -> None:
        if self._speech is not None:
            return
        if QTextToSpeech is None:
            self._set_status(self._fallback_status_message() or "Text-to-speech tidak tersedia pada instalasi ini.")
            return

        try:
            engines = list(QTextToSpeech.availableEngines())
            preferred = ["sapi", "winrt", "speechd", "flite"]
            candidates = [name for name in preferred if name in engines]
            candidates.extend(name for name in engines if name not in candidates and name != "mock")
            fallback_with_voices = None
            fallback_without_voices = None
            for engine_name in candidates:
                speech = QTextToSpeech(engine_name, self)
                if speech.state() == QTextToSpeech.State.Error:
                    speech.deleteLater()
                    continue

                try:
                    voices = list(speech.availableVoices())
                except Exception:
                    voices = []
                has_indonesian_voice = any(
                    voice.locale().name().lower().startswith("id")
                    for voice in voices
                )
                if has_indonesian_voice:
                    self._speech = speech
                    for unused in (fallback_with_voices, fallback_without_voices):
                        if unused is not None:
                            unused.deleteLater()
                    break

                if voices and fallback_with_voices is None:
                    fallback_with_voices = speech
                elif not voices and fallback_without_voices is None:
                    fallback_without_voices = speech
                else:
                    speech.deleteLater()

            if self._speech is None:
                self._speech = fallback_with_voices or fallback_without_voices
            for unused in (fallback_with_voices, fallback_without_voices):
                if unused is not None and unused is not self._speech:
                    unused.deleteLater()

            if self._speech is None:
                self._set_status(self._fallback_status_message() or "Mesin suara sistem tidak tersedia.")
                return

            self._speech.stateChanged.connect(lambda _state: self._refresh_status())
            self._speech.errorOccurred.connect(
                lambda _error, _message: self._refresh_status()
            )
            self._refresh_status()
        except Exception:
            self._speech = None
            self._set_status(
                self._fallback_status_message()
                or "Mesin text-to-speech sistem tidak dapat dijalankan."
            )

    def _refresh_status(self) -> None:
        if self._speech is None:
            if self._windows_sapi_program:
                self._set_status(self._fallback_status_message())
            return
        if self._speech.state() == QTextToSpeech.State.Error:
            self._voices = []
            self._applied_voice_key = None
            self._applied_rate = None
            if self._voice_keys:
                self._voice_keys = ()
                self.voices_changed.emit()
            self._set_status(
                self._fallback_status_message()
                or "Mesin TTS tidak siap. Periksa suara text-to-speech di sistem."
            )
            return

        try:
            available_voices = list(self._speech.availableVoices())
        except Exception:
            available_voices = []
        voices = [
            voice
            for voice in available_voices
            if voice.locale().name().lower().startswith("id")
        ]

        self._voices = voices
        voice_keys = tuple(self._voice_key(voice) for voice in voices)
        if voice_keys != self._voice_keys:
            self._voice_keys = voice_keys
            self.voices_changed.emit()
        if not self._voices:
            self._applied_voice_key = None
            self._applied_rate = None
            if self._windows_sapi_program:
                message = self._fallback_status_message()
            elif available_voices:
                message = (
                    "Voice Bahasa Indonesia belum terpasang. Pasang voice Bahasa Indonesia "
                    "di pengaturan suara sistem agar pembacaan memakai pelafalan Indonesia."
                )
            else:
                message = (
                    "Mesin TTS ditemukan, tetapi belum ada voice sistem. "
                    "Tambahkan voice text-to-speech di pengaturan suara sistem."
                )
            self._set_status(message)
            return

        preferred_key = self.selected_voice_key
        voice = next(
            (voice for voice in self._voices if self._voice_key(voice) == preferred_key),
            None,
        )
        if preferred_key != "auto" and voice is None:
            self._settings.setValue(TTS_VOICE_KEY, "auto")
            self._settings.sync()

        if voice is None:
            voice = self._voices[0]
        voice_key = self._voice_key(voice)
        if voice_key != self._applied_voice_key:
            self._speech.setVoice(voice)
            self._applied_voice_key = voice_key
        rate = self._rate_for_level(self.rate_level)
        if rate != self._applied_rate:
            self._speech.setRate(rate)
            self._applied_rate = rate
        voice_description = f"Suara pembacaan: {voice.name()} ({voice.locale().name()})."
        self._set_status(voice_description)

    @staticmethod
    def _voice_key(voice) -> str:
        return f"{voice.name()}|{voice.locale().name()}"

    @staticmethod
    def _rate_for_level(level: int) -> float:
        return -0.4 + (max(0, min(10, level)) / 10 * 0.4)

    def _set_status(self, message: str) -> None:
        if self._status_text == message:
            return
        self._status_text = message
        self.status_changed.emit(message)

    def _fallback_status_message(self) -> str | None:
        if not self._windows_sapi_program:
            return None
        return (
            "Voice Bahasa Indonesia belum terdeteksi oleh aplikasi. Windows mencoba voice "
            "Indonesia yang terpasang; jika tidak ada, voice sistem dipakai sementara dan "
            "mungkin berlogat Inggris."
        )

    def _stop_windows_speech(self) -> None:
        process = self._windows_speech_process
        if process is None:
            return
        self._windows_speech_pending = None
        if process.state() == QProcess.ProcessState.Running:
            self._write_windows_request({"stop": True})
            self._write_windows_request({"quit": True})
            process.closeWriteChannel()
            process.waitForFinished(500)
        if process.state() != QProcess.ProcessState.NotRunning:
            process.kill()
            process.waitForFinished(250)
        self._windows_speech_process = None
        process.deleteLater()

    def _stop_active_speech(self) -> None:
        if self._speech is not None:
            try:
                if self._speech.state() == QTextToSpeech.State.Speaking:
                    self._speech.stop()
            except Exception:
                pass
        process = self._windows_speech_process
        if process is not None and process.state() == QProcess.ProcessState.Running:
            self._write_windows_request({"stop": True})
        self._windows_speech_pending = None

    def _speak_with_windows_sapi(self, text: str) -> None:
        if not self._windows_sapi_program:
            self._set_status("Voice Bahasa Indonesia belum tersedia di mesin TTS ini.")
            return

        process = self._ensure_windows_speech_process()
        if process is None:
            return
        rate = max(-10, min(0, round((self.rate_level - 10) / 2)))
        payload = {
            "text": base64.b64encode(text.encode("utf-8")).decode("ascii"),
            "rate": rate,
        }
        if process.state() == QProcess.ProcessState.Running:
            self._write_windows_request(payload)
        else:
            self._windows_speech_pending = payload

    def _ensure_windows_speech_process(self) -> QProcess | None:
        process = self._windows_speech_process
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            return process
        if not self._windows_sapi_program:
            return None

        process = QProcess(self)
        process.setProgram(self._windows_sapi_program)
        process.setArguments(
            [
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-Command",
                _WINDOWS_SAPI_WORKER_SCRIPT,
            ]
        )
        process.started.connect(self._send_pending_windows_speech)
        process.readyReadStandardError.connect(
            lambda running_process=process: self._read_windows_speech_error(
                running_process
            )
        )
        process.finished.connect(
            lambda exit_code, _status, running_process=process: self._windows_speech_finished(
                running_process, exit_code
            )
        )
        process.errorOccurred.connect(
            lambda _error, running_process=process: self._windows_speech_error(
                running_process
            )
        )
        self._windows_speech_process = process
        process.start()
        return process

    def _write_windows_request(self, request: dict) -> None:
        process = self._windows_speech_process
        if process is None or process.state() != QProcess.ProcessState.Running:
            return
        line = json.dumps(request, separators=(",", ":")) + "\n"
        process.write(line.encode("ascii"))

    def _send_pending_windows_speech(self) -> None:
        payload = self._windows_speech_pending
        self._windows_speech_pending = None
        if payload is not None:
            self._write_windows_request(payload)

    def _read_windows_speech_error(self, process: QProcess) -> None:
        if process is not self._windows_speech_process:
            return
        output = (
            bytes(process.readAllStandardError())
            .decode("utf-8", errors="replace")
            .strip()
        )
        if output:
            self._set_status(
                "Voice Windows gagal diputar. Periksa pengaturan suara sistem."
            )

    def _windows_speech_finished(self, process: QProcess, exit_code: int) -> None:
        if process is not self._windows_speech_process:
            process.deleteLater()
            return
        self._windows_speech_process = None
        self._windows_speech_pending = None
        process.deleteLater()
        if exit_code != 0:
            self._set_status("Voice Windows gagal diputar. Periksa pengaturan suara sistem.")

    def _windows_speech_error(self, process: QProcess) -> None:
        if process is not self._windows_speech_process:
            return
        self._windows_speech_process = None
        self._windows_speech_pending = None
        self._set_status(
            "Voice Windows tidak dapat dijalankan. Periksa pengaturan suara sistem."
        )
        process.deleteLater()

    def _queue_speech(self, widget: QWidget, text: str) -> None:
        if not self.can_speak:
            return
        key = (id(widget), text)
        if key == self._pending_key or key == self._last_target_key:
            return
        self._stop_active_speech()
        self._pending_widget = weakref.ref(widget)
        self._pending_text = text
        self._pending_key = key
        self._hover_timer.start()

    def _queue_item_view_speech(self, item_view: QAbstractItemView, position) -> None:
        index = item_view.indexAt(position)
        if not index.isValid():
            self._clear_view_speech(item_view)
            return
        value = index.data(Qt.ItemDataRole.DisplayRole)
        if value is None or not str(value).strip():
            self._clear_view_speech(item_view)
            return

        header = item_view.model().headerData(
            index.column(), Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
        )
        prefix = (
            f"{header}, baris {index.row() + 1}"
            if header is not None and str(header).strip()
            else f"Baris {index.row() + 1}, kolom {index.column() + 1}"
        )
        text = f"{prefix}: {value}"
        text = " ".join(str(text).split())
        if len(text) > _MAX_SPEECH_LENGTH:
            text = text[:_MAX_SPEECH_LENGTH].rsplit(" ", 1)[0] + "…"

        key = (id(item_view), index.row(), index.column(), text)
        if not self.can_speak:
            return
        if key == self._pending_key or key == self._last_target_key:
            return
        self._stop_active_speech()
        self._pending_widget = weakref.ref(item_view)
        self._pending_text = text
        self._pending_key = key
        self._hover_timer.start()

    def _clear_view_speech(self, item_view: QAbstractItemView) -> None:
        pending_widget = self._pending_widget() if self._pending_widget else None
        if pending_widget is item_view:
            self._hover_timer.stop()
            self._pending_widget = None
            self._pending_text = ""
            self._pending_key = None
        last_target_widget = (
            self._last_target_widget() if self._last_target_widget else None
        )
        if last_target_widget is item_view:
            self._last_target_widget = None
            self._last_target_key = None
            self._stop_active_speech()

    @staticmethod
    def _item_view_for(widget: QWidget) -> QAbstractItemView | None:
        current = widget
        while current is not None:
            if isinstance(current, QAbstractItemView):
                return current
            current = current.parentWidget()
        return None

    def _enable_item_view_tracking(self, item_view: QAbstractItemView) -> None:
        key = id(item_view)
        if key in self._tracked_views:
            return
        viewport = item_view.viewport()
        self._tracked_views[key] = (
            weakref.ref(item_view),
            item_view.hasMouseTracking(),
            viewport.hasMouseTracking(),
        )
        item_view.setMouseTracking(True)
        viewport.setMouseTracking(True)

    def _restore_item_view_tracking(self, item_view: QAbstractItemView) -> None:
        tracking = self._tracked_views.pop(id(item_view), None)
        if tracking is None or not is_qt_object_valid(item_view):
            return
        viewport = item_view.viewport()
        if is_qt_object_valid(viewport):
            item_view.setMouseTracking(tracking[1])
            viewport.setMouseTracking(tracking[2])

    def _restore_all_item_view_tracking(self) -> None:
        for view_ref, _view_tracking, _viewport_tracking in tuple(self._tracked_views.values()):
            item_view = view_ref()
            if item_view is not None and is_qt_object_valid(item_view):
                self._restore_item_view_tracking(item_view)
        self._tracked_views.clear()

    def _speak_pending(self) -> None:
        widget = self._pending_widget() if self._pending_widget else None
        text = self._pending_text
        key = self._pending_key
        self._pending_widget = None
        self._pending_text = ""
        self._pending_key = None
        if (
            not self._enabled
            or widget is None
            or not is_qt_object_valid(widget)
            or not widget.isVisible()
            or not text
            or not self.can_speak
        ):
            return
        try:
            self._last_target_widget = weakref.ref(widget)
            self._last_target_key = key
            self._speak_text(text)
        except Exception:
            self._set_status("Pembacaan TTS gagal. Periksa suara text-to-speech di sistem.")

    def _speak_text(self, text: str) -> None:
        if self._speech is not None and self._voices:
            self._speech.setRate(self._rate_for_level(self.rate_level))
            self._speech.say(text)
        elif self._windows_sapi_program:
            self._speak_with_windows_sapi(text)
        elif self._speech is not None:
            self._speech.setRate(self._rate_for_level(self.rate_level))
            self._speech.say(text)
        else:
            self._set_status("Text-to-speech tidak tersedia pada instalasi ini.")

    def _speech_text(self, widget: QWidget) -> str:
        if not widget.isVisible() or not widget.isEnabled():
            return ""

        text = widget.accessibleName().strip()
        if not text and isinstance(widget, QAbstractButton):
            text = widget.text()
        elif not text and isinstance(widget, QLabel):
            text = widget.text()
        elif not text and isinstance(widget, QComboBox):
            text = widget.currentText()
        elif not text and isinstance(widget, QLineEdit):
            text = widget.placeholderText()
        elif not text and isinstance(widget, QTabBar):
            index = widget.tabAt(widget.mapFromGlobal(QCursor.pos()))
            if index >= 0:
                text = widget.tabText(index)
        if not text:
            text = widget.accessibleDescription().strip()

        text = html.unescape(re.sub(r"<[^>]*>", " ", text))
        if isinstance(widget, QAbstractButton):
            text = text.replace("&&", "\0").replace("&", "").replace("\0", "&")
        text = " ".join(text.split())
        if not text:
            return ""
        if len(text) > _MAX_SPEECH_LENGTH:
            text = text[:_MAX_SPEECH_LENGTH].rsplit(" ", 1)[0] + "…"
        return text


class AccessibilitySettingsPage(QWidget):
    def __init__(self, speech_controller: AccessibilitySpeechController):
        super().__init__()
        self.speech_controller = speech_controller
        self.setObjectName("accessibilitySettingsPage")
        self.setMinimumWidth(0)

        self.root_layout = QVBoxLayout(self)
        self.root_layout.setContentsMargins(ui_px(36), ui_px(30), ui_px(36), ui_px(30))
        self.root_layout.setSpacing(ui_px(18))

        self.title = QLabel("Pengaturan")
        self.title.setObjectName("settingsPageTitle")
        self.title.setAccessibleName("Pengaturan")
        self.root_layout.addWidget(self.title)

        self.subtitle = QLabel(
            "Atur cara DORA membacakan teks saat pointer diarahkan ke bagian antarmuka."
        )
        self.subtitle.setObjectName("settingsPageSubtitle")
        self.subtitle.setWordWrap(True)
        self.root_layout.addWidget(self.subtitle)

        self.card = QFrame()
        self.card.setObjectName("accessibilitySettingsCard")
        self.card.setMaximumWidth(ui_px(860))
        self.card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.card_layout = QVBoxLayout(self.card)
        self.card_layout.setContentsMargins(ui_px(24), ui_px(22), ui_px(24), ui_px(22))
        self.card_layout.setSpacing(ui_px(14))

        self.section_title = QLabel("Aksesibilitas")
        self.section_title.setObjectName("accessibilitySectionTitle")
        self.section_title.setAccessibleName("Aksesibilitas")
        self.card_layout.addWidget(self.section_title)

        self.description = QLabel(
            "Text-to-speech membacakan label, teks singkat, dan isi sel tabel setelah "
            "pointer berhenti sebentar di atasnya."
        )
        self.description.setObjectName("accessibilitySectionDescription")
        self.description.setWordWrap(True)
        self.card_layout.addWidget(self.description)

        self.toggle_row = QHBoxLayout()
        self.toggle_row.setSpacing(ui_px(16))
        self.tts_toggle = QCheckBox("Bacakan teks saat diarahkan")
        self.tts_toggle.setObjectName("accessibilityTtsToggle")
        self.tts_toggle.setAccessibleName("Bacakan teks saat diarahkan")
        self.tts_toggle.setAccessibleDescription(
            "Saat aktif, DORA membacakan label, teks singkat, dan isi sel tabel ketika "
            "pointer berhenti di atasnya."
        )
        self.tts_toggle.setChecked(speech_controller.is_enabled)
        self.tts_toggle.toggled.connect(self._on_toggle_changed)
        self.toggle_row.addWidget(self.tts_toggle, 1)

        self.toggle_state = QLabel("On" if speech_controller.is_enabled else "Off")
        self.toggle_state.setObjectName("accessibilityToggleState")
        self.toggle_state.setAccessibleName(
            f"Aksesibilitas {'On' if speech_controller.is_enabled else 'Off'}"
        )
        self.toggle_row.addWidget(self.toggle_state, 0, Qt.AlignRight | Qt.AlignVCenter)
        self.card_layout.addLayout(self.toggle_row)

        self.voice_label = QLabel("Suara Bahasa Indonesia")
        self.voice_label.setObjectName("accessibilityPreferenceLabel")
        self.card_layout.addWidget(self.voice_label)

        self.voice_row = QHBoxLayout()
        self.voice_row.setSpacing(ui_px(10))
        self.voice_selector = QComboBox()
        self.voice_selector.setObjectName("accessibilityVoiceSelector")
        self.voice_selector.setAccessibleName("Pilih suara pembacaan")
        self.voice_selector.setAccessibleDescription(
            "Pilih suara text-to-speech yang tersedia di komputer."
        )
        self.voice_selector.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.voice_selector.currentIndexChanged.connect(self._on_voice_changed)
        self.voice_row.addWidget(self.voice_selector, 1)

        self.preview_button = QPushButton("Dengar contoh")
        self.preview_button.setObjectName("accessibilityPreviewButton")
        self.preview_button.setAccessibleName("Dengar contoh suara yang dipilih")
        self.preview_button.clicked.connect(speech_controller.preview_voice)
        self.voice_row.addWidget(self.preview_button)
        self.card_layout.addLayout(self.voice_row)

        self.voice_help = QLabel(
            "Voice Indonesia diprioritaskan. Jika belum terpasang, Windows memakai voice "
            "lokal lain sementara, yang mungkin berlogat Inggris."
        )
        self.voice_help.setObjectName("accessibilityPreferenceHelp")
        self.voice_help.setWordWrap(True)
        self.card_layout.addWidget(self.voice_help)

        self.rate_heading = QHBoxLayout()
        self.rate_heading.setSpacing(ui_px(8))
        self.rate_label = QLabel("Kecepatan membaca")
        self.rate_label.setObjectName("accessibilityPreferenceLabel")
        self.rate_heading.addWidget(self.rate_label, 1)
        self.rate_value_label = QLabel()
        self.rate_value_label.setObjectName("accessibilityRateValue")
        self.rate_heading.addWidget(self.rate_value_label)
        self.card_layout.addLayout(self.rate_heading)

        self.rate_slider = QSlider(Qt.Horizontal)
        self.rate_slider.setObjectName("accessibilityRateSlider")
        self.rate_slider.setRange(0, 10)
        self.rate_slider.setValue(speech_controller.rate_level)
        self.rate_slider.setAccessibleName("Kecepatan membaca")
        self.rate_slider.setAccessibleDescription(
            "Geser ke kiri untuk membaca lebih pelan, atau ke kanan untuk kecepatan normal."
        )
        self.rate_slider.valueChanged.connect(self._on_rate_changed)
        self.card_layout.addWidget(self.rate_slider)

        self.rate_endpoints = QHBoxLayout()
        self.rate_endpoints.setSpacing(ui_px(8))
        self.slower_label = QLabel("Lebih pelan")
        self.slower_label.setObjectName("accessibilityPreferenceHelp")
        self.rate_endpoints.addWidget(self.slower_label)
        self.normal_label = QLabel("Normal")
        self.normal_label.setObjectName("accessibilityPreferenceHelp")
        self.rate_endpoints.addWidget(self.normal_label, 0, Qt.AlignRight)
        self.card_layout.addLayout(self.rate_endpoints)

        self._populate_voice_options()
        speech_controller.voices_changed.connect(self._populate_voice_options)
        self._update_rate_label(speech_controller.rate_level)
        self.rate_slider.valueChanged.connect(self._update_rate_label)

        self.voice_status = QLabel(speech_controller.status_text)
        self.voice_status.setObjectName("accessibilityVoiceStatus")
        self.voice_status.setWordWrap(True)
        self.card_layout.addWidget(self.voice_status)
        speech_controller.status_changed.connect(self.voice_status.setText)

        self.root_layout.addWidget(self.card, 0, Qt.AlignTop)
        self.root_layout.addStretch(1)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.speech_controller.load_voice_options()
        self._populate_voice_options()

    def _populate_voice_options(self) -> None:
        options = self.speech_controller.voice_options
        blocker = QSignalBlocker(self.voice_selector)
        self.voice_selector.clear()
        if options:
            for key, label in options:
                self.voice_selector.addItem(label, key)
            selected_key = self.speech_controller.selected_voice_key
            index = self.voice_selector.findData(selected_key)
            self.voice_selector.setCurrentIndex(index if index >= 0 else 0)
            self.voice_selector.setEnabled(True)
            self.preview_button.setEnabled(self.speech_controller.can_speak)
        else:
            fallback_label = (
                "Voice Windows dipakai otomatis sementara"
                if self.speech_controller.uses_windows_sapi_fallback
                else "Voice Bahasa Indonesia belum tersedia"
            )
            self.voice_selector.addItem(fallback_label, "")
            self.voice_selector.setEnabled(False)
            self.preview_button.setEnabled(self.speech_controller.can_speak)
        del blocker

    def _on_voice_changed(self, index: int) -> None:
        voice_key = self.voice_selector.itemData(index)
        if voice_key:
            self.speech_controller.set_voice(voice_key)

    def _on_rate_changed(self, level: int) -> None:
        self.speech_controller.set_rate_level(level)

    def _update_rate_label(self, level: int) -> None:
        if level <= 3:
            description = "Pelan"
        elif level <= 7:
            description = "Sedang"
        else:
            description = "Normal"
        self.rate_value_label.setText(description)

    def _on_toggle_changed(self, enabled: bool) -> None:
        self.speech_controller.set_enabled(enabled)
        state = "On" if enabled else "Off"
        self.toggle_state.setText(state)
        self.toggle_state.setAccessibleName(f"Aksesibilitas {state}")

    def apply_scale(self, _scale=None) -> None:
        margin = ui_px(36)
        self.root_layout.setContentsMargins(margin, ui_px(30), margin, ui_px(30))
        self.root_layout.setSpacing(ui_px(18))
        self.card.setMaximumWidth(ui_px(860))
        self.card_layout.setContentsMargins(ui_px(24), ui_px(22), ui_px(24), ui_px(22))
        self.card_layout.setSpacing(ui_px(14))
        self.toggle_row.setSpacing(ui_px(16))
        self.voice_row.setSpacing(ui_px(10))
        self.rate_heading.setSpacing(ui_px(8))
        self.rate_endpoints.setSpacing(ui_px(8))
