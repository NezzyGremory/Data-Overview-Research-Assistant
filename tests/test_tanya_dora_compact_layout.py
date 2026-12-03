"""Tata letak chat melayang Tanya DORA: posisi saat resize, tinggi input, kontras teks."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QStackedWidget

from app.ai.conversation_store import ConversationStore
from app.ai.knowledge_base import DoraKnowledgeBase
from app.ai.model_versioning import ModelVersionStore
from app.ui.tanya_dora_page import TanyaDoraPage


def _luminance(color: str) -> float:
    value = QColor(color)

    def channel(v: int) -> float:
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(value.red()) + 0.7152 * channel(value.green()) + 0.0722 * channel(value.blue())


def _contrast(foreground: str, background: str) -> float:
    high, low = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class TestTanyaDoraCompactLayout(unittest.TestCase):
    def setUp(self):
        self.application = QApplication.instance() or QApplication([])
        temporary = tempfile.TemporaryDirectory(prefix="tanya-compact-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.host = QStackedWidget()
        self.host.resize(1400, 800)
        self.host.show()
        self.page = TanyaDoraPage(
            conversation_store=ConversationStore(root / "history"),
            knowledge_base=DoraKnowledgeBase(root / "knowledge"),
            model_version_store=ModelVersionStore(root / "models"),
            compact_mode=True,
            parent=self.host,
        )
        self.page.show()
        self._pump()

        def cleanup():
            self.page.shutdown()
            self.page.close()
            self.page.deleteLater()
            self.host.close()
            self.application.sendPostedEvents(None, QEvent.DeferredDelete)
            self.application.processEvents()

        self.addCleanup(cleanup)

    def _pump(self, times: int = 20):
        for _ in range(times):
            self.application.processEvents()

    def test_overlay_stays_inside_the_host_when_it_is_resized(self):
        for width, height in ((1100, 700), (700, 560), (1500, 900), (480, 480)):
            self.host.resize(width, height)
            self._pump(30)
            geometry = self.page.geometry()
            self.assertGreaterEqual(geometry.left(), 0, (width, height))
            self.assertGreaterEqual(geometry.top(), 0, (width, height))
            self.assertLessEqual(geometry.right(), self.host.width(), (width, height))
            self.assertLessEqual(geometry.bottom(), self.host.height(), (width, height))

    def test_message_input_grows_with_text_and_shrinks_back(self):
        editor = self.page.message_input
        empty = editor.height()
        editor.setPlainText("satu\ndua\ntiga\nempat")
        self._pump()
        self.assertGreater(editor.height(), empty)
        editor.setPlainText("\n".join(str(i) for i in range(40)))
        self._pump()
        self.assertEqual(editor.height(), self.page._input_max_height)
        editor.clear()
        self._pump()
        self.assertLessEqual(editor.height(), empty + 6)

    def test_secondary_text_colors_meet_contrast(self):
        qss = (Path(__file__).resolve().parents[1] / "app" / "ui" / "app.qss").read_text(encoding="utf-8-sig")
        self.assertIn("#586679", qss)
        for color, background in (
            ("#586679", "#FFFFFF"),
            ("#586679", "#F1F7FF"),
            ("#4F6B83", "#FFFFFF"),
            ("#556377", "#F7FAFE"),
        ):
            self.assertGreaterEqual(_contrast(color, background), 4.5, (color, background))
        def rule(selector: str) -> str:
            start = qss.index(selector)
            return qss[start: qss.index("}", start)]

        self.assertIn("#586679", rule("#tanyaDoraSubtitle, #tanyaDoraPrivacyNote"))
        self.assertIn("#4F6B83", rule("#tanyaDoraDemoTag {"))
        self.assertNotIn("@px(9)", rule("#tanyaDoraDemoTag {"))


if __name__ == "__main__":
    unittest.main()
