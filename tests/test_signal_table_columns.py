# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
The signal table's columns, chosen from its header's right-click menu, whose
ticks leave it open, and the Δ column: each signal's Cursor 2 value minus its
Cursor 1 value.

Requires a Qt platform plugin; skipped (not failed) if none is available.
"""
from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest


def _series(name, values, labels=False):
    from core.signal_store import SignalSeries
    return SignalSeries(
        channel=1, message_name='Msg', message_id=0x100, signal_name=name, unit='u',
        timestamps=np.arange(len(values), dtype=float), values=np.asarray(values, dtype=float),
        raw_values=[f'L{v}' for v in values] if labels else [], has_labels=labels,
    )


@pytest.fixture()
def shown(panel, qapp):
    """Speed = t², Gear with labels, Temp hidden; both cursors on."""
    panel.add_series('Speed', _series('Speed', np.arange(100.0) ** 2))
    panel.add_series('Gear', _series('Gear', [1, 2, 3] * 33, labels=True))
    panel.add_series('Temp', _series('Temp', range(100)))
    panel._items['Temp'].visible = False
    panel._rebuild_curves(preserve_selection=True)
    panel.set_cursor1_enabled(True)
    panel.set_cursor2_enabled(True)
    panel.move_cursor1(3.0)
    panel.move_cursor2(10.0)
    qapp.processEvents()
    return panel


def _cell(panel, key, col):
    item = panel.table.item(panel._row_lookup[key], col)
    return item.text() if item is not None else None


def _action(panel, name):
    return next(a for a in panel._table_header_menu().actions() if a.text() == name)


# ── Δ Cursor 2 − Cursor 1 ────────────────────────────────────────────────


def test_delta_is_cursor_2_minus_cursor_1(shown):
    from gui.plot_widget import _DELTA_COL
    assert not shown.table.isColumnHidden(_DELTA_COL)
    assert _cell(shown, 'Speed', _DELTA_COL) == '91.000'            # 100 − 9
    assert _cell(shown, 'Speed', 2) == '9.000' and _cell(shown, 'Speed', 3) == '100.000'


def test_delta_follows_either_cursor(shown):
    from gui.plot_widget import _DELTA_COL
    shown.move_cursor1(12.0)
    assert _cell(shown, 'Speed', _DELTA_COL) == '-44.000'           # 100 − 144
    shown.move_cursor2(20.0)
    assert _cell(shown, 'Speed', _DELTA_COL) == '256.000'           # 400 − 144


def test_delta_of_a_label_signal_is_blank(shown):
    from gui.plot_widget import _DELTA_COL
    assert _cell(shown, 'Gear', _DELTA_COL) == ''


def test_delta_needs_both_cursors(shown):
    from gui.plot_widget import _DELTA_COL
    shown.set_cursor2_enabled(False)
    assert shown.table.isColumnHidden(_DELTA_COL)
    shown.set_cursor2_enabled(True)
    assert not shown.table.isColumnHidden(_DELTA_COL)
    shown.set_cursor1_enabled(False)
    assert shown.table.isColumnHidden(_DELTA_COL)


def test_delta_sits_after_cursor_2(panel):
    from gui.plot_widget import _DELTA_COL
    header = panel.table.horizontalHeader()
    assert header.visualIndex(_DELTA_COL) == header.visualIndex(3) + 1
    assert panel.table.horizontalHeaderItem(_DELTA_COL).text() == 'Δ C2−C1'


def test_turning_delta_back_on_fills_it(shown):
    from gui.plot_widget import DELTA_COLUMN, _DELTA_COL
    _action(shown, DELTA_COLUMN).trigger()
    assert shown.table.isColumnHidden(_DELTA_COL)
    shown.move_cursor2(20.0)                    # moved while hidden
    _action(shown, DELTA_COLUMN).trigger()
    assert _cell(shown, 'Speed', _DELTA_COL) == '391.000'           # 400 − 9


# ── Choosing columns ─────────────────────────────────────────────────────


def test_the_menu_lists_every_optional_column_in_order(panel):
    from gui.plot_widget import OPTIONAL_COLUMNS
    names = [a.text() for a in panel._table_header_menu().actions() if not a.isSeparator()]
    assert names == [*OPTIONAL_COLUMNS, 'All', 'None', 'Defaults']
    assert list(OPTIONAL_COLUMNS) == [
        'Cursor 1', 'Hex', 'Cursor 2', 'Δ C2−C1', 'Unit', 'Axis',
        'Min', 'Max', 'Mean', 'Std dev', 'RMS', 'Samples']


def test_by_default_the_cursors_their_difference_the_unit_and_the_axis(panel):
    # Each of them still waits for what it shows: a cursor's column for its
    # cursor, the axis columns for Multi-Axis.
    checked = {a.text() for a in panel._table_header_menu().actions() if a.isChecked()}
    assert checked == {'Cursor 1', 'Cursor 2', 'Δ C2−C1', 'Unit', 'Axis'}
    assert {name for name, shown in panel.column_choices().items() if shown} == checked


def test_unit_can_be_hidden_and_shown(panel):
    changes = []
    panel.columnChoicesChanged.connect(changes.append)
    assert not panel.table.isColumnHidden(4)
    _action(panel, 'Unit').trigger()
    assert panel.table.isColumnHidden(4) and not _action(panel, 'Unit').isChecked()
    _action(panel, 'Unit').trigger()
    assert not panel.table.isColumnHidden(4)
    assert [c['Unit'] for c in changes] == [False, True]


def test_a_cursor_column_turned_off_stays_off_with_its_cursor_on(panel):
    _action(panel, 'Cursor 2').trigger()
    panel.set_cursor2_enabled(True)
    assert panel.table.isColumnHidden(3)
    _action(panel, 'Cursor 2').trigger()
    assert not panel.table.isColumnHidden(3)
    panel.set_cursor1_enabled(True)
    _action(panel, 'Cursor 1').trigger()
    assert panel.table.isColumnHidden(2)


def _axis_columns_shown(panel):
    hidden = {panel.table.isColumnHidden(5), panel.table.isColumnHidden(6)}
    assert len(hidden) == 1                     # the colour and the box go together
    return hidden == {False}


def test_axis_columns_show_in_multi_axis_without_being_asked_for(panel):
    # In Multi-Axis they are how the user sees which axis is a signal's and
    # gives a signal an axis of its own.
    assert not _axis_columns_shown(panel)
    panel.set_multi_axis(True)
    assert _axis_columns_shown(panel)
    panel.set_multi_axis(False)
    assert not _axis_columns_shown(panel)


def test_axis_columns_follow_multi_axis_and_the_choice(panel):
    panel.set_multi_axis(True)
    _action(panel, 'Axis').trigger()
    assert not _axis_columns_shown(panel)       # turned off by the user
    panel.set_multi_axis(False)
    panel.set_multi_axis(True)
    assert not _axis_columns_shown(panel)       # and it stays off
    _action(panel, 'Axis').trigger()
    assert _axis_columns_shown(panel)
    panel.set_multi_axis(False)
    assert not _axis_columns_shown(panel)


@pytest.mark.parametrize('layout', ['normal', 'stacked', 'multistack'])
def test_no_other_layout_shows_the_axis_columns(panel, layout):
    if layout == 'stacked':
        panel.set_stacked(True)
    elif layout == 'multistack':
        panel.set_multistack(True)
    assert _action(panel, 'Axis').isChecked() and not _axis_columns_shown(panel)


def test_unknown_names_are_ignored(panel):
    before = panel.column_choices()
    panel.set_column_choices({'Signal': False, 'Nonsense': True})
    assert panel.column_choices() == before and not panel.table.isColumnHidden(1)


@pytest.fixture()
def window_in(qapp, monkeypatch, tmp_path):
    """Opens main windows whose settings are in tmp_path; closes them after."""
    from PySide6.QtWidgets import QMessageBox
    from gui.main_window import MainWindow

    for name in ('warning', 'critical', 'information'):
        monkeypatch.setattr(QMessageBox, name, Mock(return_value=QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    opened = []

    def window():
        opened.append(MainWindow('Osvanta Bus Log Analyzer', '00.00.99'))
        return opened[-1]

    yield window
    for w in opened:
        w.close()
    qapp.processEvents()


def test_the_choice_is_remembered(qapp, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    from gui.main_window import MainWindow

    for name in ('warning', 'critical', 'information'):
        monkeypatch.setattr(QMessageBox, name, Mock(return_value=QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    first = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
    first.plot_panel.set_column_choices({'Unit': False, 'Min': True})
    first.close()
    second = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
    try:
        choices = second.plot_panel.column_choices()
        assert (choices['Unit'], choices['Min'], choices['Max']) == (False, True, False)
        assert second.plot_panel.table.isColumnHidden(4)
    finally:
        second.close()
        qapp.processEvents()


def test_std_dev_says_how_it_is_computed(panel):
    tip = _action(panel, 'Std dev').toolTip()
    assert 'Standard deviation' in tip and 'divided by their number' in tip


def test_choices_saved_before_the_new_defaults_are_dropped_once(window_in, tmp_path):
    """Saved when every column could start on, and with no version, as the
    owner's were (all but Samples on): dropped, so the table starts from the
    defaults; a choice made since is saved with the version and kept."""
    import json
    from gui.plot_widget import (
        COLUMN_CHOICES_VERSION, COLUMN_CHOICES_VERSION_KEY, OPTIONAL_COLUMNS,
    )
    settings = tmp_path / 'osvanta_user_settings.json'
    settings.write_text(json.dumps({'signal_table_columns': {
        name: name != 'Samples' for name in OPTIONAL_COLUMNS}}), encoding='utf-8')
    defaults = {name: shown for name, (_c, shown) in OPTIONAL_COLUMNS.items()}
    first = window_in()
    assert first.plot_panel.column_choices() == defaults
    first.plot_panel.set_column_choices({'Min': True})
    saved = json.loads(settings.read_text(encoding='utf-8'))['signal_table_columns']
    assert saved[COLUMN_CHOICES_VERSION_KEY] == COLUMN_CHOICES_VERSION and saved['Min']
    second = window_in()
    assert second.plot_panel.column_choices() == {**defaults, 'Min': True}


def test_choices_saved_while_axis_started_off_get_the_axis_columns_back(window_in, tmp_path):
    """Saved by the release in which Axis started off: nobody had asked for
    it off, so it takes its default again and every other choice is kept. An
    Axis turned off since is a choice, and is kept."""
    import json
    from gui.plot_widget import COLUMN_CHOICES_VERSION, COLUMN_CHOICES_VERSION_KEY, OPTIONAL_COLUMNS
    settings = tmp_path / 'osvanta_user_settings.json'
    saved = {name: shown for name, (_c, shown) in OPTIONAL_COLUMNS.items()}
    saved.update({'Axis': False, 'Min': True, 'Unit': False, COLUMN_CHOICES_VERSION_KEY: 2})
    settings.write_text(json.dumps({'signal_table_columns': saved}), encoding='utf-8')
    first = window_in()
    choices = first.plot_panel.column_choices()
    assert (choices['Axis'], choices['Min'], choices['Unit']) == (True, True, False)
    first.plot_panel.set_multi_axis(True)
    assert _axis_columns_shown(first.plot_panel)
    first.plot_panel.set_column_shown('Axis', False)
    kept = json.loads(settings.read_text(encoding='utf-8'))['signal_table_columns']
    assert kept[COLUMN_CHOICES_VERSION_KEY] == COLUMN_CHOICES_VERSION > 2 and kept['Axis'] is False
    second = window_in()
    choices = second.plot_panel.column_choices()
    assert (choices['Axis'], choices['Min'], choices['Unit']) == (False, True, False)


def test_an_axis_turned_on_in_that_release_stays_on(window_in, tmp_path):
    import json
    from gui.plot_widget import COLUMN_CHOICES_VERSION_KEY, OPTIONAL_COLUMNS
    saved = {name: shown for name, (_c, shown) in OPTIONAL_COLUMNS.items()}
    saved.update({'Axis': True, 'Max': True, COLUMN_CHOICES_VERSION_KEY: 2})
    (tmp_path / 'osvanta_user_settings.json').write_text(
        json.dumps({'signal_table_columns': saved}), encoding='utf-8')
    choices = window_in().plot_panel.column_choices()
    assert choices['Axis'] and choices['Max']


# ── One right-click, several columns ─────────────────────────────────────


@pytest.fixture()
def open_menu(panel, qapp):
    """The header's menu, open on screen as a right-click leaves it."""
    from PySide6.QtCore import QPoint
    menu = panel._table_header_menu()
    menu.popup(QPoint(200, 200))
    qapp.processEvents()
    yield menu
    menu.close()
    qapp.processEvents()


def _menu_action(menu, name):
    return next(a for a in menu.actions() if a.text() == name)


def _click(menu, name):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton,
                     pos=menu.actionGeometry(_menu_action(menu, name)).center())


def test_a_tick_leaves_the_menu_open(panel, open_menu):
    from gui.plot_widget import _STAT_FIRST
    assert open_menu.isVisible()
    _click(open_menu, 'Min')
    _click(open_menu, 'Max')
    _click(open_menu, 'Unit')
    assert open_menu.isVisible()
    assert not panel.table.isColumnHidden(_STAT_FIRST)
    assert not panel.table.isColumnHidden(_STAT_FIRST + 1)
    assert panel.table.isColumnHidden(4)
    assert _menu_action(open_menu, 'Min').isChecked()
    assert not _menu_action(open_menu, 'Unit').isChecked()


def test_space_and_enter_tick_without_closing(panel, open_menu):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    open_menu.setActiveAction(_menu_action(open_menu, 'RMS'))
    QTest.keyClick(open_menu, Qt.Key.Key_Space)
    open_menu.setActiveAction(_menu_action(open_menu, 'Unit'))
    QTest.keyClick(open_menu, Qt.Key.Key_Return)
    assert open_menu.isVisible()
    choices = panel.column_choices()
    assert choices['RMS'] and not choices['Unit']


def test_esc_closes_it(open_menu, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.keyClick(open_menu, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert not open_menu.isVisible()


def test_the_release_that_opened_the_menu_ticks_nothing(panel, open_menu):
    """On Windows the menu opens as the right button comes up; a release that
    was not pressed on the menu is not a click."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    before = panel.column_choices()
    QTest.mouseRelease(open_menu, Qt.MouseButton.RightButton,
                       pos=open_menu.actionGeometry(_menu_action(open_menu, 'Min')).center())
    assert panel.column_choices() == before and open_menu.isVisible()


def test_all_none_and_defaults_tick_every_column_at_once(panel, open_menu):
    from gui.plot_widget import OPTIONAL_COLUMNS
    defaults = {name: shown for name, (_c, shown) in OPTIONAL_COLUMNS.items()}

    def ticks():
        return {name: _menu_action(open_menu, name).isChecked() for name in OPTIONAL_COLUMNS}

    _click(open_menu, 'All')
    assert all(panel.column_choices().values()) and all(ticks().values())
    _click(open_menu, 'None')
    assert not any(panel.column_choices().values()) and not any(ticks().values())
    assert not panel.table.isColumnHidden(1)                         # the names stay
    _click(open_menu, 'Defaults')
    assert panel.column_choices() == defaults == ticks()
    assert open_menu.isVisible()


def test_an_action_that_is_not_a_tick_still_closes_it(panel, qapp):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QAction
    from PySide6.QtTest import QTest
    menu = panel._table_header_menu()
    ran = []
    plain = QAction('Rename', menu)
    plain.triggered.connect(lambda: ran.append(True))
    menu.insertAction(menu.actions()[0], plain)
    menu.popup(QPoint(200, 200))
    qapp.processEvents()
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(plain).center())
    qapp.processEvents()
    assert ran and not menu.isVisible()
