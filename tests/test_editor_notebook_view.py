"""Tampilan notebook (sel bertumpuk ala Colab/Jupyter) pada halaman Editor Analysis."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication, QScrollArea

from app.ui.editor_analysis_page import EditorAnalysisPage


@pytest.fixture
def page(tmp_path, monkeypatch):
    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr("app.ui.editor_analysis_page.get_data_dir", lambda: tmp_path, raising=False)
    widget = EditorAnalysisPage()
    widget.resize(1200, 800)
    widget.show()
    widget.set_dataset(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), "tes.csv")
    widget._autosave_timer.stop()
    for _ in range(10):
        app.processEvents()
    yield widget
    widget._autosave_timer.stop()
    widget.hide()


def _pump():
    for _ in range(10):
        QApplication.instance().processEvents()


def test_one_cell_widget_per_step(page):
    assert len(page._cells) == len(page._steps) > 0


def test_selecting_a_cell_moves_the_live_editor(page):
    page._on_cell_select(page._steps[1])
    _pump()
    assert page._selected_step == 1
    assert page.code_editor.parentWidget() is not None
    assert page._cells[1].isAncestorOf(page.code_editor)


def test_add_duplicate_delete_keep_cells_in_sync(page):
    before = len(page._steps)
    page.add_step_button.click()
    page.duplicate_cell_button.click()
    _pump()
    assert len(page._steps) == before + 2
    assert len(page._cells) == len(page._steps)
    page.delete_cell_button.click()
    _pump()
    assert len(page._cells) == len(page._steps) == before + 1


@pytest.mark.parametrize("width", [1600, 1024, 640, 480])
def test_no_horizontal_overflow_when_narrow(page, width):
    page.resize(width, 800)
    _pump()
    for scroll in page.findChildren(QScrollArea):
        inner = scroll.widget()
        if scroll.isVisible() and inner is not None:
            assert inner.minimumSizeHint().width() <= scroll.viewport().width() + 2


def _key(page, key, text="", modifiers=None):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.keyClick(page.cells_host, key, modifiers or Qt.NoModifier)
    _pump()


def test_command_mode_insert_delete_and_undo(page):
    from PySide6.QtCore import Qt

    page._enter_command_mode()
    _pump()
    assert page._mode == "command"
    before = len(page._steps)
    _key(page, Qt.Key_B)
    assert len(page._steps) == before + 1
    assert page._selected_step == 1
    _key(page, Qt.Key_D)
    _key(page, Qt.Key_D)
    assert len(page._steps) == before
    _key(page, Qt.Key_Z)
    assert len(page._steps) == before + 1
    assert len(page._cells) == len(page._steps)
    _key(page, Qt.Key_M)
    assert page._steps[page._selected_step].get("cell_type") == "markdown"


def test_running_a_cell_keeps_outputs_in_order(page):
    import time

    page._on_cell_select(page._steps[0])
    _pump()
    page.code_editor.setPlainText("print('satu')\ndisplay(df.shape)\nprint('dua')\n7 * 6")
    page._execute_code()
    deadline = time.monotonic() + 60
    step = page._steps[0]
    while time.monotonic() < deadline:
        _pump()
        if step.get("notebook_outputs") and not page._kernel_busy and not page._execution_queue:
            break
        time.sleep(0.05)
    outputs = step.get("notebook_outputs") or []
    kinds = [item["output_type"] for item in outputs]
    assert kinds[:3] == ["stream", "display_data", "stream"]
    assert kinds[-1] == "execute_result"
    assert outputs[-1]["data"]["text/plain"] == "42"
    assert page._cells[0].counter.text() == "[1]:"
    page._shutdown_kernel()
