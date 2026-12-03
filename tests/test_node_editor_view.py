"""Tampilan Node Editor bergaya RapidMiner: operator berwarna, toolbar responsif, panel dapat disembunyikan."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication, QScrollArea

from app.ui.node_editor.page import CATEGORY_COLORS, GraphNodeItem, NodeEditorPage, PortItem


def _pump(times=15):
    for _ in range(times):
        QApplication.instance().processEvents()


@pytest.fixture
def page():
    QStandardPaths.setTestModeEnabled(True)
    QApplication.instance() or QApplication([])
    widget = NodeEditorPage()
    widget.resize(1400, 900)
    widget.show()
    _pump()
    yield widget
    widget._session_graph_timer.stop()
    widget.hide()


def test_operator_uses_category_color_and_square_ports(page):
    spec_id = next(sid for sid, spec in page.engine.specs.items() if spec.inputs and spec.outputs)
    node = page.add_node(spec_id)
    item = page.items[node.id]
    assert isinstance(item, GraphNodeItem)
    spec = page.engine.specs[page.engine.nodes[item.node_id].spec_id]
    assert item._accent.name().upper() == CATEGORY_COLORS.get(spec.category, "#5B6C80").upper()
    assert item.port_items and all(isinstance(p, PortItem) for p in item.port_items.values())


def test_palette_items_carry_a_category_icon(page):
    assert all(not item.icon().isNull() for item in page._palette_items.values())


def test_panel_toggles_hide_and_show_panels(page):
    page.palette_toggle.setChecked(False)
    page.parameter_toggle.setChecked(False)
    assert page._palette_panel.isHidden() and page._parameter_panel.isHidden()
    page.palette_toggle.setChecked(True)
    assert not page._palette_panel.isHidden()


def test_narrow_width_folds_secondary_tools_into_menu(page):
    page.resize(900, 800)
    _pump()
    assert page.export_python_button.isHidden()
    assert not page.more_button.isHidden()
    assert page.palette_toggle.isChecked() is False or page.width() >= 860
    page.resize(1500, 800)
    _pump()
    assert not page.export_python_button.isHidden()
    assert page.more_button.isHidden()


@pytest.mark.parametrize("width", [1600, 1000, 700, 480])
def test_no_horizontal_overflow(page, width):
    page.resize(width, 800)
    _pump(25)
    for scroll in page.findChildren(QScrollArea):
        inner = scroll.widget()
        if scroll.isVisible() and inner is not None:
            assert inner.minimumSizeHint().width() <= scroll.viewport().width() + 2
