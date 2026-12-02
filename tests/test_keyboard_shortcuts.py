# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
Every key the main window answers has one holder, and answers a real press.

Two shortcuts on one key are ambiguous to Qt: it runs neither, and says so
only through a signal nobody listens to. A test that emits a shortcut's
``activated`` signal itself cannot see that, so the keys are counted here,
and the plot keys are pressed for real.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tests.conftest import make_store_with_named_signals

#: Shortcuts in these contexts answer wherever the keyboard focus is in the
#: window, so two of them on one key always meet.
_WINDOW_WIDE = (Qt.ShortcutContext.WindowShortcut, Qt.ShortcutContext.ApplicationShortcut)


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    from gui.main_window import MainWindow

    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    w = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
    yield w
    w.hide()
    w.deleteLater()
    qapp.processEvents()


def _holders(window) -> dict[str, list[str]]:
    """Who holds each window-wide key: its name, and what holds it."""
    held: dict[str, list[str]] = defaultdict(list)
    for shortcut in window.findChildren(QShortcut):
        if not shortcut.key().isEmpty() and shortcut.context() in _WINDOW_WIDE:
            held[shortcut.key().toString()].append(
                f'a shortcut of {type(shortcut.parent()).__name__}')
    for action in window.findChildren(QAction):
        if action.shortcutContext() not in _WINDOW_WIDE:
            continue
        for key in action.shortcuts():
            if not key.isEmpty():
                held[key.toString()].append(f'the action {action.text()!r}')
    return held


def test_every_key_has_one_holder(window):
    twice = {key: who for key, who in _holders(window).items() if len(who) > 1}
    assert twice == {}, f'Qt runs neither of two shortcuts on one key: {twice}'


def test_the_plot_keys_are_among_them(window):
    held = _holders(window)
    for key in ('F', 'V', 'Del', 'Z', 'S', 'C', 'R', 'M', 'Space', 'Ctrl+Z', 'Ctrl+Tab'):
        assert len(held.get(key, [])) == 1, key


def _listed_keys(window) -> list[str]:
    """The keys of the Keyboard Shortcuts list that are plain key presses in
    the main window: not a click or a drag, and not a key of another window."""
    keys = []
    for shown, what in window._SHORTCUTS:
        if 'click' in shown.lower() or 'drag' in shown.lower() or what.startswith('In '):
            continue
        keys.append(QKeySequence(shown.replace(' ', '')).toString())
    return keys


def test_every_key_in_the_shortcuts_list_is_held_once(window):
    held = _holders(window)
    listed = _listed_keys(window)
    assert 'F' in listed and 'V' in listed and 'Del' in listed and len(listed) >= 20
    for key in listed:
        assert len(held.get(key, [])) == 1, f'{key}: {held.get(key, [])}'


# ── a real press ─────────────────────────────────────────────────────────

@pytest.fixture()
def plotted(window, qapp):
    """The window on screen with two signals plotted, ready for a key."""
    ts = np.arange(0.0, 10.0, 0.01)
    window.store = make_store_with_named_signals(
        {'SigA': (ts, np.sin(ts)), 'SigB': (ts, 5.0 + ts)})
    window.resize(1200, 700)
    window.show()
    window.activateWindow()
    window.raise_()
    for _ in range(40):
        qapp.processEvents()
        if window.isActiveWindow():
            break
        QTest.qWait(25)
    if not window.isActiveWindow():
        pytest.skip('the window cannot take the keyboard here (no active window)')
    window.add_signals_to_plot(list(window.store.all_keys()))
    for _ in range(5):
        qapp.processEvents()
    window.plot_panel.setFocus()
    yield window


def _box(panel):
    """The first plot row's view box, in whichever layout the plot is."""
    return panel._stacked_plots[0].vb if panel._stacked_mode else panel.plot.plotItem.vb


def _x_range(panel) -> tuple[float, float]:
    low, high = _box(panel).viewRange()[0]
    return float(low), float(high)


def _y_range(panel) -> tuple[float, float]:
    low, high = _box(panel).viewRange()[1]
    return float(low), float(high)


def _select(panel, key: str) -> None:
    table = panel.table
    for row in range(table.rowCount()):
        item = table.item(row, 1)
        if item is not None and item.data(Qt.ItemDataRole.UserRole) == key:
            table.selectRow(row)
            return
    raise AssertionError(f'{key} has no row in the signal table')


def test_f_fits_the_plot_to_the_window(plotted, qapp):
    panel = plotted.plot_panel
    _box(panel).setXRange(2.0, 3.0, padding=0)
    qapp.processEvents()
    assert _x_range(panel)[1] - _x_range(panel)[0] == pytest.approx(1.0, abs=0.05)

    QTest.keyClick(plotted, Qt.Key.Key_F)
    qapp.processEvents()

    low, high = _x_range(panel)
    assert low <= 0.0 + 0.5 and high >= 9.99 - 0.5, 'F shows the whole recording again'


def test_v_fits_the_values_and_keeps_the_time_range(plotted, qapp):
    panel = plotted.plot_panel
    _box(panel).setXRange(2.0, 3.0, padding=0)
    _box(panel).setYRange(100.0, 200.0, padding=0)
    qapp.processEvents()

    QTest.keyClick(plotted, Qt.Key.Key_V)
    qapp.processEvents()

    assert _x_range(panel) == pytest.approx((2.0, 3.0), abs=0.05), 'V leaves the time range'
    low, high = _y_range(panel)
    assert high < 100.0, 'V brings the values back into view'


def test_delete_removes_the_selected_signal(plotted, qapp):
    panel = plotted.plot_panel
    keys = panel.plotted_keys()
    assert len(keys) == 2
    _select(panel, keys[0])
    qapp.processEvents()
    assert panel.selected_keys() == [keys[0]]

    QTest.keyClick(plotted, Qt.Key.Key_Delete)
    qapp.processEvents()

    assert panel.plotted_keys() == [keys[1]]


# ── every key, pressed for real ──────────────────────────────────────────

class _Catcher(QObject):
    """Takes the shortcut event Qt sends a key's holder, so the press is
    seen and what the key does never runs: no dialog, no browser, no file."""

    def __init__(self) -> None:
        super().__init__()
        self.caught: list[tuple[QObject, bool]] = []

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Shortcut:
            self.caught.append((watched, event.isAmbiguous()))
            return True
        return False


def _keyed(window) -> dict[str, list[QObject]]:
    """The shortcuts and actions behind each window-wide key."""
    keyed: dict[str, list[QObject]] = defaultdict(list)
    for shortcut in window.findChildren(QShortcut):
        if not shortcut.key().isEmpty() and shortcut.context() in _WINDOW_WIDE:
            keyed[shortcut.key().toString()].append(shortcut)
    for action in window.findChildren(QAction):
        if action.shortcutContext() in _WINDOW_WIDE:
            for key in action.shortcuts():
                if not key.isEmpty():
                    keyed[key.toString()].append(action)
    return keyed


def test_every_key_pressed_reaches_its_one_holder(plotted, qapp):
    """Each key of the window, pressed on the keyboard with the plot in
    front: Qt hands it to the one shortcut that holds it, and not as an
    ambiguous press. Keys that are off until there is something to act on
    (Decode, Save, Esc) are switched on for the press. A key of a panel that
    is not open (the Table's Ctrl+C) is not on the keyboard, and is left out."""
    window = plotted
    keyed = _keyed(window)
    assert len(keyed) >= 28, sorted(keyed)
    catcher = _Catcher()
    for holders in keyed.values():
        for holder in holders:
            holder.setEnabled(True)
            holder.installEventFilter(catcher)
    wrong, pressed = {}, 0
    try:
        for key, holders in sorted(keyed.items()):
            if any(isinstance(h, QShortcut) and not h.parent().isVisible() for h in holders):
                continue
            pressed += 1
            catcher.caught.clear()
            window.plot_panel.setFocus()
            QTest.keySequence(window, QKeySequence(key))
            for modifier in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt):
                QTest.keyRelease(window, modifier)
            qapp.processEvents()
            if len(holders) != 1:
                wrong[key] = f'{len(holders)} holders'
            elif catcher.caught != [(holders[0], False)]:
                wrong[key] = ('not handed to its holder' if not catcher.caught
                              else f'handed over {len(catcher.caught)} time(s), '
                                   f'ambiguous: {[a for _, a in catcher.caught]}')
    finally:
        for holders in keyed.values():
            for holder in holders:
                holder.removeEventFilter(catcher)
    assert QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier
    assert wrong == {}
    assert pressed >= 28
