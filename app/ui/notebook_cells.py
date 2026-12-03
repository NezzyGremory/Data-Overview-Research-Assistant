"""Presentation widgets for the notebook-style Editor Analysis page.

These widgets only draw cells, gutters and outputs. All data stays in the
page's ``_steps`` list and every action is reported through signals, so the
kernel, autosave and notebook import/export code is unchanged.
"""

from __future__ import annotations

import base64
import math

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QBoxLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPlainTextEdit,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from app.ui.scale import ui_px

RUN_BLUE = QColor("#006bb8")
RUN_BLUE_SOFT = QColor("#e8f1ff")
RUN_DISABLED = QColor("#b4b9c0")


class FlowLayout(QLayout):
    """Lay widgets left to right and wrap to the next line when space runs out."""

    def __init__(self, parent=None, spacing: int = 8):
        super().__init__(parent)
        self._items = []
        self._spacing = spacing
        self._height_cache: dict[int, int] = {}
        self.setContentsMargins(0, 0, 0, 0)

    def invalidate(self):
        self._height_cache.clear()
        super().invalidate()

    def addItem(self, item):
        self._items.append(item)
        self._height_cache.clear()

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        self._height_cache.clear()
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        cached = self._height_cache.get(width)
        if cached is None:
            cached = self._arrange(QRect(0, 0, width, 0), apply=False)
            self._height_cache[width] = cached
        return cached

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(), margins.top() + margins.bottom())

    def _arrange(self, rect, apply):
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x, y, line_height = area.x(), area.y(), 0
        for item in self._items:
            if item.widget() is not None and item.widget().isHidden():
                continue
            hint = item.sizeHint()
            if x + hint.width() > area.right() + 1 and line_height > 0:
                x = area.x()
                y += line_height + self._spacing
                line_height = 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + margins.bottom()


class CellRunButton(QAbstractButton):
    """Round play button that turns into a spinner while its cell is running."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(ui_px(34), ui_px(34))
        self._state = "idle"  # idle | queued | running
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(70)
        self._timer.timeout.connect(self._tick)
        self.setAccessibleName("Jalankan sel")

    def state(self) -> str:
        return self._state

    def set_state(self, state: str):
        if state == self._state:
            return
        self._state = state
        if state == "running":
            self._timer.start()
        else:
            self._timer.stop()
        self.setToolTip("Sel sedang berjalan" if state == "running" else (
            "Menunggu giliran" if state == "queued" else "Jalankan sel (Ctrl+Enter)"
        ))
        self.update()

    def _tick(self):
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRect(1, 1, self.width() - 2, self.height() - 2)
        enabled = self.isEnabled()
        hovered = self.underMouse() and enabled
        color = RUN_BLUE if enabled else RUN_DISABLED
        if hovered or self.hasFocus():
            painter.setPen(Qt.NoPen)
            painter.setBrush(RUN_BLUE_SOFT)
            painter.drawEllipse(rect)
        if self.hasFocus():
            painter.setPen(QPen(RUN_BLUE, 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(rect.adjusted(1, 1, -1, -1))
        center = rect.center()
        size = min(rect.width(), rect.height())
        if self._state == "running":
            pen = QPen(color, max(2, size // 12))
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            arc = rect.adjusted(size // 5, size // 5, -size // 5, -size // 5)
            painter.drawArc(arc, -self._angle * 16, 270 * 16)
            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            half = size // 9
            painter.drawRect(center.x() - half, center.y() - half, half * 2, half * 2)
        elif self._state == "queued":
            pen = QPen(color, max(2, size // 14))
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            arc = rect.adjusted(size // 5, size // 5, -size // 5, -size // 5)
            painter.drawEllipse(arc)
        else:
            path = QPainterPath()
            w = size * 0.34
            h = size * 0.40
            left = center.x() - w * 0.38
            path.moveTo(left, center.y() - h / 2)
            path.lineTo(left + w, center.y())
            path.lineTo(left, center.y() + h / 2)
            path.closeSubpath()
            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            painter.drawPath(path)

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.update()


class AutoHeightBrowser(QTextBrowser):
    """Rich text view that grows with its content up to ``max_height``."""

    def __init__(self, parent=None, max_height: int = 420):
        super().__init__(parent)
        self._max_height = max_height
        self.setFrameShape(QFrame.NoFrame)
        self.setOpenExternalLinks(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.document().setDocumentMargin(ui_px(4))

    def set_max_height(self, value: int):
        self._max_height = value
        self.fit_height()

    def fit_height(self):
        width = self.viewport().width()
        if width <= 0:
            width = max(1, self.width() - 2)
        self.document().setTextWidth(width)
        height = math.ceil(self.document().size().height()) + 4
        hbar = self.horizontalScrollBar()
        if hbar.isVisible():
            height += hbar.height()
        self.setFixedHeight(max(ui_px(24), min(height, self._max_height)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            QTimer.singleShot(0, self.fit_height)

    def setHtml(self, text):
        super().setHtml(text)
        self.fit_height()

    def setMarkdown(self, text):
        super().setMarkdown(text)
        self.fit_height()


class StaticCodeView(QPlainTextEdit):
    """Read-only highlighted code shown for cells that are not being edited."""

    clicked = Signal()

    def __init__(self, highlighter_cls, parent=None, max_lines: int = 22):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setCursor(Qt.PointingHandCursor)
        self.setTextInteractionFlags(Qt.NoTextInteraction)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._max_lines = max_lines
        self._highlighter = highlighter_cls(self.document()) if highlighter_cls else None
        self.setFocusPolicy(Qt.NoFocus)

    def set_source(self, text: str):
        if self.toPlainText() != text:
            self.setPlainText(text)
        self.fit_height()

    def fit_height(self):
        lines = max(1, min(self.document().blockCount(), self._max_lines))
        line_height = self.fontMetrics().lineSpacing()
        extra = ui_px(20)
        if self.horizontalScrollBar().isVisible():
            extra += self.horizontalScrollBar().height()
        self.setFixedHeight(lines * line_height + extra)

    def mousePressEvent(self, event):
        self.clicked.emit()
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self.fit_height)


class CellOutputView(QFrame):
    """Text, tables and charts produced by one executed cell."""

    exportRequested = Signal(object, object, object)  # label, pixmap, position

    OUTPUT_CSS = (
        "body { color: #202124; font-family: 'Inter', 'Segoe UI', sans-serif; font-size: 13px; }"
        "pre { font-family: 'Intel One Mono', Consolas, monospace; font-size: 13px; margin: 0; }"
        "table { border-collapse: collapse; margin: 4px 0; }"
        "th { background-color: #f1f3f4; font-weight: 600; text-align: right; }"
        "td, th { padding: 3px 10px; border: 1px solid #dadce0; }"
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("notebookCellOutput")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(ui_px(8))
        self.text = AutoHeightBrowser(self, max_height=ui_px(420))
        self.text.setObjectName("notebookCellOutputText")
        self.text.document().setDefaultStyleSheet(self.OUTPUT_CSS)
        self._layout.addWidget(self.text)
        self._graph_host = QWidget(self)
        self._graph_layout = QVBoxLayout(self._graph_host)
        self._graph_layout.setContentsMargins(0, 0, 0, 0)
        self._graph_layout.setSpacing(ui_px(10))
        self._layout.addWidget(self._graph_host)
        self._pixmaps: list[QPixmap] = []
        self._labels: list[QLabel] = []
        self._signature = None
        self.hide()

    def set_content(self, html_body: str, charts: list, has_error: bool):
        signature = (html_body, tuple(charts[:8]), has_error)
        if signature == self._signature:
            return
        self._signature = signature
        self.text.setProperty("error", bool(has_error))
        self.text.style().unpolish(self.text)
        self.text.style().polish(self.text)
        self._clear_graphs()
        for chart in charts[:8]:
            try:
                image = QImage.fromData(base64.b64decode(chart), "PNG")
            except Exception:
                continue
            if image.isNull():
                continue
            pixmap = QPixmap.fromImage(image)
            label = QLabel()
            label.setObjectName("notebookCellGraph")
            label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            label.setAccessibleName("Grafik analisis. Klik kanan untuk ekspor gambar")
            label.setToolTip("Klik kanan untuk ekspor gambar")
            label.setContextMenuPolicy(Qt.CustomContextMenu)
            label.customContextMenuRequested.connect(
                lambda position, graph=pixmap, source=label: self.exportRequested.emit(
                    source, graph, position
                )
            )
            self._pixmaps.append(pixmap)
            self._labels.append(label)
            self._graph_layout.addWidget(label)
        has_text = bool(html_body)
        self.text.setVisible(has_text)
        if has_text:
            self.text.setHtml(f"<body>{html_body}</body>")
        self._graph_host.setVisible(bool(self._labels))
        self._fit_graphs()
        self.setVisible(has_text or bool(self._labels))

    def _clear_graphs(self):
        while self._graph_layout.count():
            item = self._graph_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._pixmaps = []
        self._labels = []

    def _fit_graphs(self):
        available = max(1, self.width())
        for label, pixmap in zip(self._labels, self._pixmaps):
            target = min(pixmap.width(), available)
            label.setPixmap(pixmap.scaledToWidth(target, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self._fit_graphs()


class NotebookCellWidget(QFrame):
    """One notebook cell: gutter, input area and output area."""

    selectRequested = Signal(object)
    runRequested = Signal(object)

    COMPACT_WIDTH = 640

    def __init__(self, step: dict, highlighter_cls, parent=None):
        super().__init__(parent)
        self.step = step
        self.index = 0
        self._selected = False
        self._compact = False
        self.setObjectName("notebookCell")
        self.setProperty("selected", False)
        self.setProperty("kind", "code")
        self.setAttribute(Qt.WA_StyledBackground, True)

        self._root = QBoxLayout(QBoxLayout.LeftToRight, self)
        self._root.setContentsMargins(ui_px(8), ui_px(8), ui_px(12), ui_px(10))
        self._root.setSpacing(ui_px(10))

        self.gutter = QWidget(self)
        self.gutter.setObjectName("notebookGutter")
        self._gutter_layout = QBoxLayout(QBoxLayout.TopToBottom, self.gutter)
        self._gutter_layout.setContentsMargins(0, 0, 0, 0)
        self._gutter_layout.setSpacing(ui_px(4))
        self.run_button = CellRunButton(self.gutter)
        self.run_button.clicked.connect(lambda: self.runRequested.emit(self.step))
        self.counter = QLabel("[ ]", self.gutter)
        self.counter.setObjectName("notebookCellCounter")
        self.counter.setAlignment(Qt.AlignCenter)
        self.counter.setToolTip("Nomor eksekusi sel")
        self._gutter_layout.addWidget(self.run_button, 0, Qt.AlignHCenter)
        self._gutter_layout.addWidget(self.counter, 0, Qt.AlignHCenter)
        self._gutter_layout.addStretch(1)
        self.gutter.setFixedWidth(ui_px(52))
        self._root.addWidget(self.gutter, 0)

        self.body = QWidget(self)
        body_layout = QVBoxLayout(self.body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(ui_px(8))
        self.title = QLabel("", self.body)
        self.title.setObjectName("notebookCellTitle")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        body_layout.addWidget(self.title)

        self.static_code = StaticCodeView(highlighter_cls, self.body)
        self.static_code.setObjectName("notebookCellStaticCode")
        self.static_code.clicked.connect(lambda: self.selectRequested.emit(self.step))
        body_layout.addWidget(self.static_code)
        self.static_markdown = AutoHeightBrowser(self.body, max_height=ui_px(360))
        self.static_markdown.setObjectName("notebookCellMarkdown")
        self.static_markdown.document().setDefaultStyleSheet(CellOutputView.OUTPUT_CSS)
        self.static_markdown.viewport().installEventFilter(self)
        body_layout.addWidget(self.static_markdown)

        self.live_slot = QWidget(self.body)
        self.live_slot_layout = QVBoxLayout(self.live_slot)
        self.live_slot_layout.setContentsMargins(0, 0, 0, 0)
        self.live_slot_layout.setSpacing(0)
        body_layout.addWidget(self.live_slot)
        self.live_slot.hide()

        self.output = CellOutputView(self.body)
        body_layout.addWidget(self.output)
        self._root.addWidget(self.body, 1)

    # -- hosting of the single live editor -------------------------------
    def host_live(self, frame: QWidget):
        self.live_slot_layout.addWidget(frame)
        frame.show()

    def release_live(self, frame: QWidget):
        self.live_slot_layout.removeWidget(frame)

    # -- state -------------------------------------------------------------
    def _repolish(self):
        self.style().unpolish(self)
        self.style().polish(self)

    def set_selected(self, selected: bool):
        changed = self.property("selected") != selected
        self._selected = selected
        self.setProperty("selected", selected)
        cell_type = self.step.get("cell_type", "code")
        self.live_slot.setVisible(selected)
        self.static_code.setVisible(not selected and cell_type != "markdown")
        self.static_markdown.setVisible(not selected and cell_type == "markdown")
        if changed:
            self._repolish()

    def update_from_step(self, step: dict):
        self.step = step
        cell_type = step.get("cell_type", "code")
        has_error = bool(step.get("has_error"))
        changed = self.property("kind") != cell_type or self.property("error") != has_error
        self.setProperty("kind", cell_type)
        self.setProperty("error", has_error)
        count = step.get("execution_count")
        is_code = cell_type == "code"
        self.counter.setVisible(is_code)
        self.run_button.setVisible(is_code)
        self.counter.setText(f"[{count}]" if count else "[ ]")
        self.title.setText(str(step.get("title") or ""))
        source = str(step.get("code") or "")
        if not self._selected:
            if cell_type == "markdown":
                if self.static_markdown.property("source") != source:
                    self.static_markdown.setProperty("source", source)
                    self.static_markdown.setMarkdown(source or "*Sel teks kosong. Klik untuk mengedit.*")
            else:
                self.static_code.set_source(source)
        self.static_code.setVisible(not self._selected and cell_type != "markdown")
        self.static_markdown.setVisible(not self._selected and cell_type == "markdown")
        if changed:
            self._repolish()

    def set_compact(self, compact: bool):
        if compact == self._compact:
            return
        self._compact = compact
        self._root.setDirection(QBoxLayout.TopToBottom if compact else QBoxLayout.LeftToRight)
        self._gutter_layout.setDirection(QBoxLayout.LeftToRight if compact else QBoxLayout.TopToBottom)
        self.gutter.setMinimumWidth(0)
        self.gutter.setMaximumWidth(16777215 if compact else ui_px(52))
        if not compact:
            self.gutter.setFixedWidth(ui_px(52))
        self._gutter_layout.setAlignment(
            self.run_button, Qt.AlignLeft if compact else Qt.AlignHCenter
        )

    def eventFilter(self, watched, event):
        if watched is self.static_markdown.viewport() and event.type() == event.Type.MouseButtonPress:
            self.selectRequested.emit(self.step)
            return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event):
        if not self._selected:
            self.selectRequested.emit(self.step)
        super().mousePressEvent(event)
