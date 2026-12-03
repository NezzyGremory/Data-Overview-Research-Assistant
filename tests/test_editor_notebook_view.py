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
