# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
The Table view: the plotted signals as a table, one row per sample time of
any of them, each cell the signal's latest value then. Rows and Cursor 1
follow each other.

Requires a Qt platform plugin; skipped (not failed) if none is available.
"""
from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from PySide6.QtCore import Qt


def _series(name, ts, vs, labels=None, unit='u'):
    from core.signal_store import SignalSeries
    return SignalSeries(
        channel=1, message_name='Msg', message_id=0x100, signal_name=name, unit=unit,
        timestamps=np.asarray(ts, dtype=float), values=np.asarray(vs, dtype=float),
        raw_values=list(labels) if labels else [], has_labels=bool(labels),
    )


@pytest.fixture()
def view(qapp):
    from gui.tabular_view import TabularView
    v = TabularView()
    v.set_series([
        _series('Speed', [0.0, 1.0, 2.0], [10, 20, 30], unit='km/h'),
        _series('Gear', [0.5, 2.0], [1, 2], labels=['Low', 'High'], unit=''),
    ])
    yield v
    v.close()


def _text(view, row, col):
    return view.model.cell_text(row, col)


def test_one_row_per_sample_time_of_any_signal(view):
    assert view.model.times.tolist() == [0.0, 0.5, 1.0, 2.0]
    assert view.model.columnCount() == 3
    headers = [view.model.headerData(c, Qt.Orientation.Horizontal) for c in range(3)]
    assert headers == ['Time s', 'Speed [km/h]', 'Gear']


def test_each_cell_is_the_latest_value_then(view):
    rows = [[_text(view, r, c) for c in range(3)] for r in range(4)]
    assert rows == [['0.000000', '10', ''],
                    ['0.500000', '10', 'Low'],
                    ['1.000000', '20', 'Low'],
                    ['2.000000', '30', 'High']]


def test_held_values_are_grey(view):
    model = view.model
    held = model.data(model.index(1, 1), Qt.ItemDataRole.ForegroundRole)   # Speed at 0.5
    fresh = model.data(model.index(2, 1), Qt.ItemDataRole.ForegroundRole)  # Speed at 1.0
    assert held is not None and fresh is None


def test_a_row_click_asks_for_cursor_1_there(view):
    asked = []
    view.timeClicked.connect(asked.append)
    view._on_clicked(view.model.index(2, 1))
    assert asked == [1.0]


def test_go_to_time_selects_the_row_at_or_before_it(view):
    asked = []
    view.timeClicked.connect(asked.append)
    view.go_to.setText('1.7')
    view._on_go_to()
    assert view.table.selectionModel().selectedRows()[0].row() == 2
    assert asked == [1.0]


def test_copy_gives_the_selected_rows_with_the_header(view, qapp):
    from PySide6.QtGui import QGuiApplication
    view.table.selectRow(3)
    view.copy_selection()
    assert QGuiApplication.clipboard().text().splitlines() == [
        'Time s\tSpeed [km/h]\tGear', '2.000000\t30\tHigh']


def test_the_union_is_capped_as_export_caps_it(qapp, monkeypatch):
    from gui import tabular_view
    from gui.tabular_view import TabularView
    monkeypatch.setattr(tabular_view, '_MAX_GRID_POINTS', 3)
    v = TabularView()
    v.set_series([_series('A', [0, 1, 2, 3, 4], [0, 1, 2, 3, 4])])
    assert v.model.rowCount() == 3 and v.model.truncated
    assert 'first 3' in v.summary.text()


def test_its_header_is_a_band_its_summary_one_line_cut_when_narrow(view, qapp):
    from gui.panel_area import HeaderBand
    from gui.trace_header import ElidedLabel
    header = view.header
    assert isinstance(header, HeaderBand)
    assert view.name_label.text() == 'Table' and view.name_label.parentWidget() is header
    assert view.go_to.parentWidget() is header and view.summary.parentWidget() is header
    assert isinstance(view.summary, ElidedLabel) and not view.summary.wordWrap()
    view.resize(900, 300)
    view.show()
    qapp.processEvents()
    wide = header.height()
    assert not view.summary.is_elided()
    view.resize(170, 300)
    qapp.processEvents()
    # Narrow, it is cut with "…" (the whole of it in its tooltip), and the
    # header grows no taller: it used to wrap into a tall column.
    assert header.height() == wide
    assert view.summary.is_elided() and view.summary.shown_text().endswith('…')
    assert view.summary.text().startswith('  4 rows')


# ── In the window ────────────────────────────────────────────────────────


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    from gui.main_window import MainWindow

    for name in ('warning', 'critical', 'information'):
        monkeypatch.setattr(QMessageBox, name, Mock(return_value=QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    w = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
    panel = w.plot_panel
    panel.add_series('Speed', _series('Speed', [0.0, 1.0, 2.0], [10, 20, 30]))
    panel.add_series('Temp', _series('Temp', [0.5, 1.5], [5, 6]))
    panel._rebuild_curves(preserve_selection=True)
    yield w
    w.close()
    qapp.processEvents()


def _left_and_width(panel, widget):
    from PySide6.QtCore import QPoint
    return widget.mapTo(panel, QPoint(0, 0)).x(), widget.width()


def test_the_table_button_puts_the_table_right_of_the_plot(window, qapp):
    panel = window.plot_panel
    window.resize(1400, 800)
    window.show()
    qapp.processEvents()
    assert not panel.tabular.isVisible()
    window.btn_table.setChecked(True)
    qapp.processEvents()
    assert panel.table_view_active()
    assert panel.view_stack.isVisible() and panel.tabular.isVisible()      # both shown
    # A panel right of the plot, narrower than it (gui.panel_area).
    plot, table = (_left_and_width(panel, widget) for widget in (panel.view_stack, panel.tabular))
    assert plot[0] < table[0]                                              # plot left
    assert plot[1] > table[1] > 0
    assert panel.tabular.model.columnCount() == 3
    window.btn_table.setChecked(False)
    qapp.processEvents()
    assert not panel.table_view_active() and not panel.tabular.isVisible()
    assert panel.view_stack.isVisible()


def test_beside_the_plot_its_header_names_it_and_has_the_panels_buttons(window, qapp):
    panel = window.plot_panel
    window.resize(1400, 800)
    window.show()
    window.btn_table.setChecked(True)
    qapp.processEvents()
    table = panel.tabular
    buttons = panel.panels.panel('table').buttons
    assert table.name_label.isVisible() and table.name_label.text() == 'Table'
    assert buttons.isVisible() and buttons.parentWidget() is table.header
    assert buttons.geometry().right() == table.header.width() - 1
    buttons.close_button.click()
    qapp.processEvents()
    assert not panel.table_view_active() and not table.isVisible()


def test_the_table_keeps_the_width_it_was_dragged_to(window, qapp):
    panel = window.plot_panel
    window.resize(1400, 800)
    window.show()
    qapp.processEvents()
    window.btn_table.setChecked(True)
    qapp.processEvents()
    splitter = panel.tabular.parentWidget().parentWidget().parentWidget()   # its place's
    total = sum(splitter.sizes())
    splitter.setSizes([total - 300, 300])
    qapp.processEvents()
    window.btn_table.setChecked(False)
    qapp.processEvents()
    window.btn_table.setChecked(True)
    qapp.processEvents()
    from gui.panel_area import CARD_INSET
    assert abs(panel.tabular.width() + 2 * CARD_INSET - 300) <= 2      # inside its card


def test_hidden_signals_are_left_out_and_changes_follow(window, qapp):
    panel = window.plot_panel
    window.btn_table.setChecked(True)
    panel._items['Temp'].visible = False
    panel._rebuild_curves(preserve_selection=True)
    qapp.processEvents()
    assert panel.tabular.model.columnCount() == 2


def test_a_row_click_places_cursor_1(window):
    panel = window.plot_panel
    window.btn_table.setChecked(True)
    panel.tabular._on_clicked(panel.tabular.model.index(3, 0))   # t = 1.5
    assert window.btn_cursor1.isChecked()
    assert panel.v_line.value() == pytest.approx(1.5)


def test_cursor_1_moving_selects_its_row(window):
    panel = window.plot_panel
    window.btn_cursor1.setChecked(True)
    window.btn_table.setChecked(True)
    panel.move_cursor1(0.6)
    assert panel.tabular.table.selectionModel().selectedRows()[0].row() == 1   # t = 0.5
    panel.move_cursor1(1.7)
    assert panel.tabular.table.selectionModel().selectedRows()[0].row() == 3   # t = 1.5
