"""Accessibility preferences and system text-to-speech support."""

from __future__ import annotations

import html
import re
import weakref

from shiboken6 import isValid as is_qt_object_valid

from PySide6.QtCore import QEvent, QObject, QSettings, QSignalBlocker, QTimer, Qt, Signal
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


class AccessibilitySpeechController(QObject):
    status_changed = Signal(str)
    voices_changed = Signal()

    def __init__(self, parent: QWidget, settings: QSettings):
        super().__init__(parent)
        self._settings = settings
        self._application = QApplication.instance()
        self._speech = None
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
        if self._enabled:
            self._ensure_engine()

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def status_text(self) -> str:
        return self._status_text

    @property
    def voice_options(self) -> list[tuple[str, str]]:
        if not self._voices:
            return []
        options = [("auto", "Otomatis — Bahasa Indonesia jika tersedia")]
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
        if self._speech is not None:
            rate = self._rate_for_level(level)
            self._speech.setRate(rate)
            self._applied_rate = rate

    def preview_voice(self) -> None:
        self._ensure_engine()
        if self._speech is None or not self._voices:
            return
        try:
            self._speech.setRate(self._rate_for_level(self.rate_level))
            if self._speech.state() == QTextToSpeech.State.Speaking:
                self._speech.stop()
            self._speech.say("Halo. Ini contoh suara dan kecepatan baca yang dipilih.")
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
            if self._speech is None:
                return
        else:
            self._hover_timer.stop()
            self._pending_widget = None
            self._pending_text = ""
            self._pending_key = None
            self._last_target_widget = None
            self._last_target_key = None
            self._restore_all_item_view_tracking()
            if self._speech is not None:
                self._speech.stop()
            self._set_status("Pembacaan otomatis nonaktif.")

    def eventFilter(self, watched, event):
        if (
            not self._enabled
            or self._speech is None
            or not self._voices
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
            self._set_status("Text-to-speech tidak tersedia pada instalasi ini.")
            return

        try:
            engines = list(QTextToSpeech.availableEngines())
            preferred = ["sapi", "winrt", "speechd", "flite"]
            candidates = [name for name in preferred if name in engines]
            candidates.extend(name for name in engines if name not in candidates and name != "mock")
            for engine_name in candidates:
                speech = QTextToSpeech(engine_name, self)
                if speech.state() == QTextToSpeech.State.Error:
                    speech.deleteLater()
                    continue
                self._speech = speech
                break

            if self._speech is None:
                self._set_status("Mesin suara sistem tidak tersedia.")
                return

            self._speech.stateChanged.connect(lambda _state: self._refresh_status())
            self._speech.errorOccurred.connect(
                lambda _error, _message: self._refresh_status()
            )
            self._refresh_status()
        except Exception:
            self._speech = None
            self._set_status("Mesin text-to-speech sistem tidak dapat dijalankan.")

    def _refresh_status(self) -> None:
        if self._speech is None:
            return
        if self._speech.state() == QTextToSpeech.State.Error:
            self._voices = []
            self._applied_voice_key = None
            self._applied_rate = None
            if self._voice_keys:
                self._voice_keys = ()
                self.voices_changed.emit()
            self._set_status("Mesin TTS tidak siap. Periksa suara text-to-speech di sistem.")
            return

        try:
            voices = list(self._speech.availableVoices())
        except Exception:
            voices = []

        self._voices = voices
        voice_keys = tuple(self._voice_key(voice) for voice in voices)
        if voice_keys != self._voice_keys:
            self._voice_keys = voice_keys
            self.voices_changed.emit()
        if not self._voices:
            self._applied_voice_key = None
            self._applied_rate = None
            self._set_status(
                "Mesin TTS ditemukan, tetapi suara sistem belum tersedia. "
                "Tambahkan suara text-to-speech di pengaturan sistem."
            )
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
            voice = next(
                (
                    voice
                    for voice in self._voices
                    if voice.locale().name().lower().startswith("id")
                ),
                self._voices[0],
            )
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

    def _queue_speech(self, widget: QWidget, text: str) -> None:
        if self._speech is None or not self._voices:
            return
        key = (id(widget), text)
        if key == self._pending_key or key == self._last_target_key:
            return
        if self._speech.state() == QTextToSpeech.State.Speaking:
            self._speech.stop()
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
        if self._speech is None or not self._voices:
            return
        if key == self._pending_key or key == self._last_target_key:
            return
        if self._speech.state() == QTextToSpeech.State.Speaking:
            self._speech.stop()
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
            if self._speech is not None:
                self._speech.stop()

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
            or self._speech is None
            or not self._voices
        ):
            return
        try:
            self._last_target_widget = weakref.ref(widget)
            self._last_target_key = key
            self._speech.say(text)
        except Exception:
            self._set_status("Pembacaan TTS gagal. Periksa suara text-to-speech di sistem.")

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

        self.voice_label = QLabel("Suara pembacaan")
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
            "Pilihan suara mengikuti paket text-to-speech yang terpasang di Windows."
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
        else:
            self.voice_selector.addItem("Suara sistem belum tersedia", "")
            self.voice_selector.setEnabled(False)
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
