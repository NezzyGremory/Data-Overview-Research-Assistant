"""Presentation widgets for the notebook-style Editor Analysis page.

These widgets only draw cells, gutters and outputs. All data stays in the
page's ``_steps`` list and every action is reported through signals, so the
kernel, autosave and notebook import/export code is unchanged.
"""

from __future__ import annotations

import base64
import math

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QBoxLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from app.ui.scale import ui_px

RUN_BLUE = QColor("#006bb8")
RUN_BLUE_SOFT = QColor("#e8f1ff")
RUN_DISABLED = QColor("#b4b9c0")
PROMPT_WIDTH = 74


def _draw_icon(painter: QPainter, kind: str, color: QColor):
    """Draw a 16x16 line icon in the JupyterLab style."""
    pen = QPen(color, 1.5)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    def filled(path: QPainterPath):
        painter.save()
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawPath(path)
        painter.restore()

    def triangle(x0, y0, x1, y1, x2, y2) -> QPainterPath:
        path = QPainterPath()
        path.moveTo(x0, y0)
        path.lineTo(x1, y1)
        path.lineTo(x2, y2)
        path.closeSubpath()
        return path

    if kind == "save":
        painter.drawRoundedRect(QRectF(2.5, 2.5, 11, 11), 1.5, 1.5)
        painter.drawRect(QRectF(5.5, 2.5, 5, 3.5))
        painter.drawRect(QRectF(4.8, 9, 6.4, 4.5))
    elif kind == "add":
        painter.drawLine(QPointF(8, 3), QPointF(8, 13))
        painter.drawLine(QPointF(3, 8), QPointF(13, 8))
    elif kind == "cut":
        painter.drawEllipse(QPointF(4.8, 11.6), 2.1, 2.1)
        painter.drawEllipse(QPointF(11.2, 11.6), 2.1, 2.1)
        painter.drawLine(QPointF(6.3, 10.1), QPointF(11.5, 2.5))
        painter.drawLine(QPointF(9.7, 10.1), QPointF(4.5, 2.5))
    elif kind in {"copy", "duplicate"}:
        painter.drawRoundedRect(QRectF(5.5, 5.5, 8, 8), 1, 1)
        painter.drawPolyline([QPointF(10.5, 3.5), QPointF(10.5, 2.5), QPointF(2.5, 2.5), QPointF(2.5, 10.5), QPointF(3.5, 10.5)])
    elif kind == "paste":
        painter.drawRoundedRect(QRectF(3, 3.5, 10, 10.5), 1, 1)
        painter.drawRoundedRect(QRectF(5.75, 2, 4.5, 3), 1, 1)
    elif kind == "run":
        filled(triangle(4.5, 2.5, 13, 8, 4.5, 13.5))
    elif kind == "stop":
        path = QPainterPath()
        path.addRoundedRect(QRectF(4, 4, 8, 8), 1, 1)
        filled(path)
    elif kind == "restart":
        painter.drawArc(QRectF(2.8, 2.8, 10.4, 10.4), 100 * 16, 290 * 16)
        filled(triangle(7.2, 0.6, 10.6, 2.9, 7.0, 5.0))
    elif kind == "fast_forward":
        filled(triangle(1.8, 3.5, 8, 8, 1.8, 12.5))
        filled(triangle(8, 3.5, 14.2, 8, 8, 12.5))
    elif kind == "up":
        painter.drawLine(QPointF(8, 13), QPointF(8, 3))
        painter.drawPolyline([QPointF(4, 7), QPointF(8, 3), QPointF(12, 7)])
    elif kind == "down":
        painter.drawLine(QPointF(8, 3), QPointF(8, 13))
        painter.drawPolyline([QPointF(4, 9), QPointF(8, 13), QPointF(12, 9)])
    elif kind == "insert_above":
        painter.drawRoundedRect(QRectF(2.5, 8.5, 11, 5), 1, 1)
        painter.drawLine(QPointF(8, 1.5), QPointF(8, 6.5))
        painter.drawLine(QPointF(5.5, 4), QPointF(10.5, 4))
    elif kind == "insert_below":
        painter.drawRoundedRect(QRectF(2.5, 2.5, 11, 5), 1, 1)
        painter.drawLine(QPointF(8, 9.5), QPointF(8, 14.5))
        painter.drawLine(QPointF(5.5, 12), QPointF(10.5, 12))
    elif kind == "delete":
        painter.drawLine(QPointF(2.5, 4.5), QPointF(13.5, 4.5))
        painter.drawPolyline([QPointF(6, 4.5), QPointF(6, 2.5), QPointF(10, 2.5), QPointF(10, 4.5)])
        painter.drawPolyline([QPointF(4, 4.5), QPointF(4.8, 13.5), QPointF(11.2, 13.5), QPointF(12, 4.5)])
        painter.drawLine(QPointF(6.7, 7), QPointF(6.9, 11))
        painter.drawLine(QPointF(9.3, 7), QPointF(9.1, 11))
    elif kind == "template":
        painter.drawRoundedRect(QRectF(2.5, 2.5, 11, 11), 1.5, 1.5)
        painter.drawLine(QPointF(2.5, 6), QPointF(13.5, 6))
        painter.drawLine(QPointF(6.5, 6), QPointF(6.5, 13.5))


def notebook_icon(kind: str, color: str = "#424242", size: int = 16) -> QIcon:
    """Return a crisp line icon (drawn at 2x) for the notebook toolbars."""
    icon = QIcon()
    for mode, tint in ((QIcon.Normal, color), (QIcon.Disabled, "#b4b9c0")):
        ratio = 2
        pixmap = QPixmap(size * ratio, size * ratio)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.scale(size * ratio / 16, size * ratio / 16)
        _draw_icon(painter, kind, QColor(tint))
        painter.end()
        pixmap.setDevicePixelRatio(ratio)
        icon.addPixmap(pixmap, mode)
    return icon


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
        height = math.ceil(self.document().size().height()) + 2 * self.frameWidth() + 4
        hbar = self.horizontalScrollBar()
        if hbar.isVisible():
            height += hbar.height()
        self.setFixedHeight(max(ui_px(24), min(height, self._max_height)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            QTimer.singleShot(0, self, self.fit_height)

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
        blocks = self.document().blockCount()
        # A trailing newline adds an empty block that Jupyter does not show.
        if blocks > 1 and not self.document().lastBlock().text().strip():
            blocks -= 1
        lines = max(1, min(blocks, self._max_lines))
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


class _PromptLabel(QLabel):
    """Prompt column (``[n]:`` / ``Out[n]:``) that reports clicks."""

    clicked = Signal()

    def mousePressEvent(self, event):
        self.clicked.emit()
        event.accept()


class CellOutputView(QFrame):
    """Ordered outputs of one executed cell, laid out like Jupyter.

    ``set_items`` receives a list of dicts with ``kind`` (``stdout``,
    ``stderr``, ``error``, ``html``, ``result`` or ``image``), ``content``
    (HTML, or base64 PNG for images) and an optional ``prompt``.
    """

    exportRequested = Signal(object, object, object)  # label, pixmap, position
    toggleRequested = Signal()

    OUTPUT_CSS = (
        "body { color: #212121; font-family: 'Inter', 'Segoe UI', sans-serif; font-size: 13px; }"
        "pre { font-family: 'Intel One Mono', Consolas, monospace; font-size: 13px; margin: 0; white-space: pre-wrap; }"
        "table { border-collapse: collapse; margin: 2px 0; }"
        "th { background-color: #f5f5f5; font-weight: 600; text-align: right; }"
        "td, th { padding: 4px 10px; border: 1px solid #e0e0e0; text-align: right; }"
        "h1, h2, h3, h4 { color: #212121; }"
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("notebookCellOutput")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(ui_px(4))
        self.collapsed_bar = QPushButton("· · ·", self)
        self.collapsed_bar.setObjectName("notebookCollapsedOutput")
        self.collapsed_bar.setCursor(Qt.PointingHandCursor)
        self.collapsed_bar.setToolTip("Output disembunyikan. Klik (atau tekan O) untuk menampilkan.")
        self.collapsed_bar.setFixedHeight(ui_px(22))
        self.collapsed_bar.clicked.connect(self.toggleRequested)
        self._layout.addWidget(self.collapsed_bar)
        self.collapsed_bar.hide()
        self._rows_host = QWidget(self)
        self._rows_layout = QVBoxLayout(self._rows_host)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(ui_px(4))
        self._layout.addWidget(self._rows_host)
        self._pixmaps: list[QPixmap] = []
        self._labels: list[QLabel] = []
        self._prompts: list[QLabel] = []
        # Python references keep the subclass wrappers (and their QSS type) alive.
        self._rows: list[QWidget] = []
        self._browsers: list[AutoHeightBrowser] = []
        self._browsers_by_row: list[AutoHeightBrowser | None] = []
        self._rendered: list[dict] = []
        self._signature = None
        self._prompt_visible = True
        # Kept for compatibility with older callers and tests.
        self.text = AutoHeightBrowser(self, max_height=ui_px(420))
        self.text.hide()
        self.hide()

    # -- public API --------------------------------------------------------
    def set_prompt_visible(self, visible: bool):
        self._prompt_visible = visible
        for prompt in self._prompts:
            prompt.setVisible(visible)

    def set_content(self, html_body: str, charts: list, has_error: bool):
        items = []
        if html_body:
            items.append({"kind": "error" if has_error else "html", "content": html_body})
        items.extend({"kind": "image", "content": chart} for chart in charts[:8])
        self.set_items(items)

    def set_items(self, items: list[dict], collapsed: bool = False):
        signature = (tuple((item.get("kind"), item.get("content"), item.get("prompt", "")) for item in items), collapsed)
        if signature == self._signature:
            return
        self._signature = signature
        self.collapsed_bar.setVisible(bool(items) and collapsed)
        self._rows_host.setVisible(bool(items) and not collapsed)
        merged = self._merge(items) if items and not collapsed else []
        if not self._extend_rows(merged):
            self._clear_rows()
            for item in merged:
                self._add_row(item)
        self._rendered = merged
        if merged:
            self._fit_graphs()
        self.setVisible(bool(items))

    def _extend_rows(self, merged: list[dict]) -> bool:
        """Update rows in place when output only grew (streaming); False if a rebuild is needed."""
        previous = self._rendered
        if not previous or len(merged) < len(previous) or len(self._browsers_by_row) != len(previous):
            return False
        last = len(previous) - 1
        if previous[:last] != merged[:last]:
            return False
        old, new = previous[last], merged[last]
        if (old["kind"], old.get("prompt", "")) != (new["kind"], new.get("prompt", "")):
            return False
        if old["content"] != new["content"]:
            browser = self._browsers_by_row[last]
            if browser is None:
                return False
            browser.setHtml(f"<body>{new['content']}</body>")
        for item in merged[len(previous):]:
            self._add_row(item)
        return True

    # -- rows --------------------------------------------------------------
    @staticmethod
    def _merge(items: list[dict]) -> list[dict]:
        merged: list[dict] = []
        for item in items:
            kind = item.get("kind", "html")
            prompt = item.get("prompt", "")
            previous = merged[-1] if merged else None
            if (
                previous is not None
                and kind in {"stdout", "stderr", "html"}
                and previous["kind"] == kind
                and not prompt
                and not previous.get("prompt")
            ):
                previous["content"] += item.get("content", "")
            else:
                merged.append({"kind": kind, "content": item.get("content", ""), "prompt": prompt})
        return merged

    def _add_row(self, item: dict):
        # Rows are built without a parent and attached once complete: the main
        # window watches ChildAdded, and a half-constructed Python subclass seen
        # there gets the wrong wrapper (lost QSS type, stray scale baselines).
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(ui_px(6))
        prompt = _PromptLabel(item.get("prompt", ""))
        prompt.setObjectName("notebookOutputPrompt")
        prompt.setProperty("notebookOutput", True)
        prompt.setAlignment(Qt.AlignRight | Qt.AlignTop)
        prompt.setFixedWidth(ui_px(PROMPT_WIDTH))
        prompt.setCursor(Qt.PointingHandCursor)
        prompt.setToolTip("Klik untuk menyembunyikan output")
        prompt.clicked.connect(self.toggleRequested)
        prompt.setVisible(self._prompt_visible)
        row_layout.addWidget(prompt, 0)
        kind = item["kind"]
        browser = None
        if kind == "image":
            pixmap = self._decode(item["content"])
            if pixmap is None:
                prompt.deleteLater()
                row.deleteLater()
                self._browsers_by_row.append(None)
                return
            label = QLabel()
            label.setObjectName("notebookCellGraph")
            label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            label.setAccessibleName("Grafik analisis. Klik kanan untuk ekspor gambar")
            label.setToolTip("Klik kanan untuk ekspor gambar")
            label.setContextMenuPolicy(Qt.CustomContextMenu)
            label.customContextMenuRequested.connect(
                lambda position, graph=pixmap, source=label: self.exportRequested.emit(source, graph, position)
            )
            self._pixmaps.append(pixmap)
            self._labels.append(label)
            row_layout.addWidget(label, 1)
        else:
            browser = AutoHeightBrowser(None, max_height=ui_px(420))
            browser.setObjectName("notebookCellOutputText")
            browser.setProperty("notebookOutput", True)
            browser.setProperty("variant", kind)
            browser.document().setDefaultStyleSheet(self.OUTPUT_CSS)
            browser.setHtml(f"<body>{item['content']}</body>")
            self._browsers.append(browser)
            row_layout.addWidget(browser, 1)
        self._prompts.append(prompt)
        self._browsers_by_row.append(browser)
        self._rows.append(row)
        self._rows_layout.addWidget(row)

    @staticmethod
    def _decode(chart: str) -> QPixmap | None:
        try:
            image = QImage.fromData(base64.b64decode(chart), "PNG")
        except Exception:
            return None
        if image.isNull():
            return None
        return QPixmap.fromImage(image)

    def _clear_rows(self):
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._pixmaps = []
        self._labels = []
        self._prompts = []
        self._rows = []
        self._browsers = []
        self._browsers_by_row = []
        self._rendered = []

    # Old name used by the page before ordered outputs existed.
    _clear_graphs = _clear_rows

    def _fit_graphs(self):
        prompt_width = ui_px(PROMPT_WIDTH) + ui_px(6) if self._prompt_visible else 0
        available = max(1, self.width() - prompt_width)
        for label, pixmap in zip(self._labels, self._pixmaps):
            logical_width = pixmap.width() / max(1.0, pixmap.devicePixelRatio())
            target = int(min(logical_width, available))
            label.setPixmap(pixmap.scaledToWidth(max(1, target), Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self._fit_graphs()


class NotebookCellWidget(QFrame):
    """One notebook cell: ``[n]:`` prompt, input area and ordered outputs."""

    selectRequested = Signal(object)   # click on the code: select and edit
    commandRequested = Signal(object)  # click on the cell frame: select, command mode
    editRequested = Signal(object)     # double click on rendered Markdown
    runRequested = Signal(object)
    outputToggleRequested = Signal(object)

    COMPACT_WIDTH = 640

    def __init__(self, step: dict, highlighter_cls, parent=None):
        super().__init__(parent)
        self.step = step
        self.index = 0
        self._selected = False
        self._editing = False
        self._compact = False
        self._run_state = "idle"
        self.setObjectName("notebookCell")
        self.setProperty("selected", False)
        self.setProperty("mode", "command")
        self.setProperty("kind", "code")
        self.setAttribute(Qt.WA_StyledBackground, True)

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(ui_px(4), ui_px(5), ui_px(12), ui_px(5))
        self._root.setSpacing(ui_px(4))

        self._input_row = QBoxLayout(QBoxLayout.LeftToRight)
        self._input_row.setSpacing(ui_px(6))
        self.gutter = QWidget(self)
        self.gutter.setObjectName("notebookGutter")
        self._gutter_layout = QBoxLayout(QBoxLayout.TopToBottom, self.gutter)
        self._gutter_layout.setContentsMargins(0, ui_px(6), 0, 0)
        self._gutter_layout.setSpacing(ui_px(2))
        self.counter = _PromptLabel("[ ]:", self.gutter)
        self.counter.setObjectName("notebookCellCounter")
        self.counter.setAlignment(Qt.AlignRight | Qt.AlignTop)
        self.counter.setToolTip("Nomor eksekusi sel")
        self.counter.clicked.connect(lambda: self.commandRequested.emit(self.step))
        self.run_button = CellRunButton(self.gutter)
        self.run_button.setFixedSize(ui_px(26), ui_px(26))
        self.run_button.clicked.connect(lambda: self.runRequested.emit(self.step))
        policy = self.run_button.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.run_button.setSizePolicy(policy)
        self._gutter_layout.addWidget(self.counter, 0, Qt.AlignRight)
        self._gutter_layout.addWidget(self.run_button, 0, Qt.AlignRight)
        self._gutter_layout.addStretch(1)
        self.gutter.setFixedWidth(ui_px(PROMPT_WIDTH))
        self._input_row.addWidget(self.gutter, 0)

        self.body = QWidget(self)
        body_layout = QVBoxLayout(self.body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(ui_px(6))
        # The DORA step title is kept for tooltips and the hidden step list.
        self.title = QLabel("", self.body)
        self.title.setObjectName("notebookCellTitle")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.title.hide()
        body_layout.addWidget(self.title)

        self.static_code = StaticCodeView(highlighter_cls, self.body)
        self.static_code.setObjectName("notebookCellStaticCode")
        self.static_code.clicked.connect(lambda: self.selectRequested.emit(self.step))
        body_layout.addWidget(self.static_code)
        self.static_markdown = AutoHeightBrowser(self.body, max_height=ui_px(2000))
        self.static_markdown.setObjectName("notebookCellMarkdown")
        self.static_markdown.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.static_markdown.document().setDefaultStyleSheet(CellOutputView.OUTPUT_CSS)
        self.static_markdown.viewport().installEventFilter(self)
        body_layout.addWidget(self.static_markdown)

        self.live_slot = QWidget(self.body)
        self.live_slot_layout = QVBoxLayout(self.live_slot)
        self.live_slot_layout.setContentsMargins(0, 0, 0, 0)
        self.live_slot_layout.setSpacing(0)
        body_layout.addWidget(self.live_slot)
        self.live_slot.hide()
        self._input_row.addWidget(self.body, 1)
        self._root.addLayout(self._input_row)

        self.output = CellOutputView(self)
        self.output.toggleRequested.connect(lambda: self.outputToggleRequested.emit(self.step))
        self._root.addWidget(self.output)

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

    def _apply_visibility(self):
        cell_type = self.step.get("cell_type", "code")
        show_editor = self._selected and self._editing
        self.live_slot.setVisible(show_editor)
        self.static_code.setVisible(not show_editor and cell_type != "markdown")
        self.static_markdown.setVisible(not show_editor and cell_type == "markdown")
        self.run_button.setVisible(cell_type == "code" and (self._selected or self._run_state != "idle"))

    def set_selected(self, selected: bool, editing: bool = True):
        changed = self.property("selected") != selected
        self._selected = selected
        self._editing = editing
        self.setProperty("selected", selected)
        self._apply_visibility()
        if changed:
            self._repolish()

    def set_mode(self, mode: str):
        if self.property("mode") != mode:
            self.setProperty("mode", mode)
            self._repolish()

    def set_run_state(self, state: str):
        self._run_state = state
        self.run_button.set_state(state)
        self._update_prompt()
        self._apply_visibility()

    def _update_prompt(self):
        if self.step.get("cell_type", "code") != "code":
            self.counter.setText("")
            return
        if self._run_state in {"running", "queued"}:
            self.counter.setText("[*]:")
            return
        count = self.step.get("execution_count")
        self.counter.setText(f"[{count}]:" if count else "[ ]:")

    def update_from_step(self, step: dict):
        self.step = step
        cell_type = step.get("cell_type", "code")
        has_error = bool(step.get("has_error"))
        changed = self.property("kind") != cell_type or self.property("error") != has_error
        self.setProperty("kind", cell_type)
        self.setProperty("error", has_error)
        self.counter.setVisible(True)
        self._update_prompt()
        title = str(step.get("title") or "")
        self.title.setText(title)
        self.gutter.setToolTip(title)
        source = str(step.get("code") or "")
        if cell_type == "markdown":
            if self.static_markdown.property("source") != source:
                self.static_markdown.setProperty("source", source)
                self.static_markdown.setMarkdown(source or "*Sel Markdown kosong. Klik dua kali untuk mengedit.*")
        else:
            self.static_code.set_source(source)
        self._apply_visibility()
        if changed:
            self._repolish()

    def set_compact(self, compact: bool):
        if compact == self._compact:
            return
        self._compact = compact
        self._input_row.setDirection(QBoxLayout.TopToBottom if compact else QBoxLayout.LeftToRight)
        self._gutter_layout.setDirection(QBoxLayout.LeftToRight if compact else QBoxLayout.TopToBottom)
        self.gutter.setMinimumWidth(0)
        self.gutter.setMaximumWidth(16777215 if compact else ui_px(PROMPT_WIDTH))
        if not compact:
            self.gutter.setFixedWidth(ui_px(PROMPT_WIDTH))
        alignment = Qt.AlignLeft if compact else Qt.AlignRight
        self._gutter_layout.setAlignment(self.counter, alignment)
        self._gutter_layout.setAlignment(self.run_button, alignment)
        self.output.set_prompt_visible(not compact)

    def eventFilter(self, watched, event):
        if watched is self.static_markdown.viewport():
            if event.type() == event.Type.MouseButtonDblClick:
                self.editRequested.emit(self.step)
                return True
            if event.type() == event.Type.MouseButtonPress:
                self.commandRequested.emit(self.step)
                return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event):
        self.commandRequested.emit(self.step)
        super().mousePressEvent(event)
