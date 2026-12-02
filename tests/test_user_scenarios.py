# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
What a user does in a working day, end to end, in a real window with a real
decode: no worker or reader is faked.

- Start the application and open a configuration of ten tabs that names its
  measurement: the measurement is decoded and every tab plotted.
- Use a configuration as a template: applied to a measurement already
  decoded, not the one it names.
- Zoom in, zoom out and pan at different times, with Cursor 1, Cursor 2 and
  markers placed along the way, in every plot mode.
- Open several measurements one after another and apply the same template to
  each.

Each runs on a CSV signal file, a decoded MF4, and an ASC log decoded through
a DBC (CLAUDE.md rule 08: a change to one format is checked in the others).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

PLOT_TYPES = ('normal', 'stacked', 'multi_axis', 'multistack')
COLOURS = ('#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#46f0f0')
TABS = 10


# ── Measurements ─────────────────────────────────────────────────────────


def _csv(path: Path, scale: float = 1.0, signals: int = 8, rows: int = 400) -> Path:
    header = 'Timestamps [s],' + ','.join(f'Sig{i} [V]' for i in range(signals))
    lines = [header] + [
        f'{row * 0.025:.3f},' + ','.join(f'{scale * (row % (17 + i)) + i:.3f}'
                                         for i in range(signals))
        for row in range(rows)
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def _mf4(path: Path, scale: float = 1.0, signals: int = 8, rows: int = 400) -> Path:
    from asammdf import MDF, Signal
    t = np.arange(rows, dtype=np.float64) * 0.025
    mdf = MDF(version='4.10')
    mdf.append([Signal(scale * np.sin(t * (i + 1)) + i, t, name=f'Sig{i}', unit='V')
                for i in range(signals)], comment='')
    mdf.save(path, overwrite=True)
    mdf.close()
    return path


class Measurements:
    """Files of one format, each with the same signals: (path, database)."""

    def __init__(self, kind: str, folder: Path, asc: Path | None, dbc: Path | None):
        self.kind, self.folder, self._asc, self.dbc = kind, folder, asc, dbc

    def make(self, name: str, scale: float = 1.0) -> Path:
        path = self.folder / f'{name}.{self.kind}'
        if self.kind == 'csv':
            return _csv(path, scale)
        if self.kind == 'mf4':
            return _mf4(path, scale)
        shutil.copyfile(self._asc, path)      # the same frames under another name
        return path


@pytest.fixture(params=['csv', 'mf4', 'asc'])
def measurements(request, tmp_path):
    if request.param == 'asc':
        asc = request.getfixturevalue('asc_path')
        dbc = request.getfixturevalue('sample_dbc_path')
        return Measurements('asc', tmp_path, asc, dbc)
    return Measurements(request.param, tmp_path, None, None)


# ── The window ───────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def no_other_dialog(monkeypatch):
    """A dialog the scenario does not expect fails it, instead of waiting
    for a click that never comes."""
    from PySide6.QtWidgets import QDialog

    def refuse(dialog):
        raise AssertionError(f'unexpected dialog: {type(dialog).__name__} '
                             f'{dialog.windowTitle()!r}')

    monkeypatch.setattr(QDialog, 'exec', refuse)


@pytest.fixture()
def boxes(monkeypatch):
    """Every message box: an error or a warning fails the scenario."""
    told = {name: Mock(return_value=QMessageBox.StandardButton.Ok)
            for name in ('critical', 'warning', 'information')}
    for name, mock in told.items():
        monkeypatch.setattr(QMessageBox, name, mock)
    told['question'] = Mock(return_value=QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QMessageBox, 'question', told['question'])
    return told


@pytest.fixture()
def raised(monkeypatch):
    """Exceptions Qt hands to sys.excepthook: any one fails the scenario."""
    seen = []
    monkeypatch.setattr(sys, 'excepthook', lambda *info: seen.append(info[1]))
    return seen


@pytest.fixture()
def new_window(qapp, monkeypatch, tmp_path):
    from gui.main_window import MainWindow
    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    made = []

    def make():
        window = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
        window.resize(1400, 850)
        window.show()
        qapp.processEvents()
        made.append(window)
        return window

    yield make
    for window in made:
        _wait_until_idle(window, qapp)
        window._session_restore = False
        window.close()
    qapp.processEvents()


def _wait_until_idle(window, qapp, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while ((window._thread is not None or window._calc_thread is not None)
           and time.monotonic() < deadline):
        qapp.processEvents()
        time.sleep(0.005)
    for _ in range(5):
        qapp.processEvents()
    assert window._thread is None and window._calc_thread is None, 'Decode did not finish'


def _decode(window, qapp, path: Path, dbc: Path | None) -> None:
    """Open Measurement and Decode, as the toolbar does."""
    from core.channel_config import ChannelConfig
    if dbc is not None and window.channel_config.is_empty():
        window.channel_config = ChannelConfig.from_single_dbc(str(dbc))
    window.measurement_path = str(path)
    window.blf_path = str(path)
    window.load_data()
    _wait_until_idle(window, qapp)
    assert window.store is not None and window.store.all_keys()


def _signal_keys(new_window, qapp, path: Path, dbc: Path | None) -> list[str]:
    """The keys a decode of *path* gives, plottable ones, in name order."""
    window = new_window()
    _decode(window, qapp, path, dbc)
    keys = sorted(key for key in window.store.all_keys()
                  if window.store.get_series(key).sample_count > 1)
    assert len(keys) >= 3, keys
    window._release_store()      # lets go of the file, as opening another does
    return keys


def _template(keys: list[str], measurement: Path | None, dbc: Path | None,
              duration: float) -> dict:
    """Ten tabs, every plot mode, two to four signals each, with colours,
    cursors and markers: a configuration as Save configuration writes it."""
    tabs = []
    for index in range(TABS):
        count = min(2 + index % 3, len(keys))
        chosen = [keys[(index + offset) % len(keys)] for offset in range(count)]
        tabs.append({
            'name': f'View {index + 1}',
            'plot_type': PLOT_TYPES[index % len(PLOT_TYPES)],
            'cursor1': index % 2 == 0,
            'cursor2': index % 3 == 0,
            'signals': [{'key': key, 'color': COLOURS[(index + n) % len(COLOURS)]}
                        for n, key in enumerate(chosen)],
        })
    return {
        'measurement_path': str(measurement) if measurement else None,
        'dbc_path': str(dbc) if dbc else None,
        'tabs': tabs,
        'current_tab': 3,
        'synchronize_tabs': True,
        'markers': [{'time': duration * 0.25, 'name': 'Start of test'},
                    {'time': duration * 0.75, 'name': 'End of test'}],
    }


def _open_configuration(window, monkeypatch, tmp_path, config: dict, name: str) -> Path:
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (str(path), ''))
    window.load_configuration()
    return path


def _assert_tabs_as_in(window, config: dict) -> None:
    panels = window.plot_tabs.panels()
    assert len(panels) == len(config['tabs'])
    assert window.plot_tabs.names() == [tab['name'] for tab in config['tabs']]
    for panel, tab in zip(panels, config['tabs']):
        wanted = [signal['key'] for signal in tab['signals']]
        assert panel.plotted_keys() == wanted, tab['name']
        mode = tab['plot_type']
        assert panel._stacked_mode == (mode in ('stacked', 'multistack')), tab['name']
        assert panel._multi_axis == (mode == 'multi_axis'), tab['name']
        assert panel._multistack_mode == (mode == 'multistack'), tab['name']
        for signal in tab['signals']:
            plotted = panel._items[signal['key']]
            assert plotted.color == signal['color']
            # Drawn from the measurement decoded now, not an earlier one.
            assert plotted.series is window.store.get_series(signal['key'])
        assert [m.name for m in panel.markers()] == [m['name'] for m in config['markers']]
    assert window.plot_tabs.bar.currentIndex() == config['current_tab']


def _no_trouble(boxes, raised, window) -> None:
    assert raised == []
    assert not boxes['critical'].called, boxes['critical'].call_args
    assert not boxes['warning'].called, boxes['warning'].call_args
    assert 'Signal not found' not in window.log_box.toPlainText()


# ── 4.1 Start, open a configuration of ten tabs with its measurement ──────


def test_a_new_window_opens_a_configuration_of_ten_tabs_and_its_measurement(
        qapp, new_window, measurements, boxes, raised, monkeypatch, tmp_path):
    recording = measurements.make('recording')
    keys = _signal_keys(new_window, qapp, recording, measurements.dbc)
    config = _template(keys, recording, measurements.dbc, 10.0)

    window = new_window()                 # the application just started
    assert window.store is None and window.plot_tabs.count() == 1
    _open_configuration(window, monkeypatch, tmp_path, config, 'ten_tabs')
    _wait_until_idle(window, qapp)
    qapp.processEvents()

    assert window.measurement_path == str(recording)
    assert window.store is not None
    _assert_tabs_as_in(window, config)
    boxes['question'].assert_not_called()      # nothing decoded yet: nothing to ask
    _no_trouble(boxes, raised, window)
    # Every tab draws, the one on screen and the others when shown.
    for index in range(TABS):
        window.plot_tabs.bar.setCurrentIndex(index)
        qapp.processEvents()
        window.plot_panel.grab()
    assert raised == []


# ── 4.2 A configuration as a template for the measurement decoded now ────


def test_a_configuration_is_a_template_for_the_measurement_decoded_now(
        qapp, new_window, measurements, boxes, raised, monkeypatch, tmp_path):
    original = measurements.make('original')
    keys = _signal_keys(new_window, qapp, original, measurements.dbc)
    config = _template(keys, original, measurements.dbc, 10.0)
    other = measurements.make('another_day', scale=2.0)

    window = new_window()
    _decode(window, qapp, other, measurements.dbc)
    decoded = window.store
    # "Yes — keep current data, plot signals from config"
    boxes['question'].return_value = QMessageBox.StandardButton.Yes
    _open_configuration(window, monkeypatch, tmp_path, config, 'template')
    qapp.processEvents()

    boxes['question'].assert_called_once()
    assert window._thread is None                       # no second decode
    assert window.store is decoded                      # the measurement of now
    assert window.measurement_path == str(other)
    _assert_tabs_as_in(window, config)
    _no_trouble(boxes, raised, window)


def test_a_template_whose_measurement_is_gone_still_applies(
        qapp, new_window, boxes, raised, monkeypatch, tmp_path):
    recording = _csv(tmp_path / 'recording.csv')
    keys = _signal_keys(new_window, qapp, recording, None)
    config = _template(keys, tmp_path / 'deleted_long_ago.csv', None, 10.0)

    window = new_window()
    _decode(window, qapp, recording, None)
    _open_configuration(window, monkeypatch, tmp_path, config, 'template')
    qapp.processEvents()

    _assert_tabs_as_in(window, config)
    _no_trouble(boxes, raised, window)


# ── 4.3 Zoom, pan, cursors and markers at different times ────────────────


def _cell(panel, key: str, column: int) -> str:
    return panel.table.item(panel._row_lookup[key], column).text()


def _value_at(series, t: float) -> str:
    from gui.plot_widget import PlotPanel
    index = PlotPanel._nearest_index(series.timestamps, t)
    return f'{float(series.values[index]):.3f}'


@pytest.mark.parametrize('mode', PLOT_TYPES)
def test_zoom_pan_cursors_and_markers_at_different_times(
        qapp, new_window, boxes, raised, mode, tmp_path):
    recording = _csv(tmp_path / 'recording.csv', rows=2000)   # 0 to 50 s
    window = new_window()
    _decode(window, qapp, recording, None)
    keys = sorted(window.store.all_keys())[:3]
    window._set_plot_type(mode)
    window.add_signals_to_plot(keys)
    qapp.processEvents()
    panel = window.plot_panel
    panel.fit_to_window()
    qapp.processEvents()
    whole = panel.time_range()
    end = float(window.store.get_series(keys[0]).numpy_timestamps()[-1])
    assert whole[0] <= 0.0 and whole[1] >= end

    panel.set_cursor1_enabled(True)
    panel.set_cursor2_enabled(True)
    placed = []
    for t in (0.1 * end, 0.5 * end, 0.9 * end):
        half = end / 40
        # Zoom in on t.
        panel.zoom_to_time(t - half, t + half, margin=0)
        qapp.processEvents()
        shown = panel.time_range()
        assert shown[0] == pytest.approx(t - half, abs=half * 0.05)
        assert shown[1] == pytest.approx(t + half, abs=half * 0.05)
        # Zoom in further, about t, as the mouse wheel does.
        box = panel._driving_vb()
        box.scaleBy(x=0.5, center=(t, 0.0))
        qapp.processEvents()
        shown = panel.time_range()
        assert shown[1] - shown[0] == pytest.approx(half, rel=0.05)
        assert shown[0] < t < shown[1]
        # Pan later in time, as a drag does.
        box.translateBy(x=half / 2)
        qapp.processEvents()
        moved = panel.time_range()
        assert moved[0] == pytest.approx(shown[0] + half / 2, abs=half * 0.05)
        # Zoom out, about t.
        box.scaleBy(x=8.0, center=(t, 0.0))
        qapp.processEvents()
        shown = panel.time_range()
        assert shown[1] - shown[0] == pytest.approx(8 * half, rel=0.05)
        # Cursor 1 at t, Cursor 2 a little later: the table shows each
        # signal's value there.
        panel.move_cursor1(t)
        panel.move_cursor2(t + half / 4)
        qapp.processEvents()
        for key in keys:
            series = window.store.get_series(key)
            assert _cell(panel, key, 2) == _value_at(series, t), key
            assert _cell(panel, key, 3) == _value_at(series, t + half / 4), key
        # A marker where Cursor 1 is.
        placed.append(panel.add_marker_at_cursor1())
        panel.grab()

    assert [m.time for m in panel.markers()] == pytest.approx(
        [0.1 * end, 0.5 * end, 0.9 * end])
    assert [m.name for m in panel.markers()] == ['M1', 'M2', 'M3']
    # Back to each marker: the view centres on it and keeps its zoom.
    width = panel.time_range()[1] - panel.time_range()[0]
    for marker in placed:
        panel.go_to_marker(marker)
        qapp.processEvents()
        shown = panel.time_range()
        assert shown[1] - shown[0] == pytest.approx(width, rel=0.05)
        assert shown[0] <= marker.time <= shown[1]
    # Zoom out to all of it.
    panel.fit_to_window()
    qapp.processEvents()
    assert panel.time_range()[0] <= 0.0 and panel.time_range()[1] >= end
    panel.grab()
    _no_trouble(boxes, raised, window)


# ── 4.5 Several measurements in turn, the same template applied to each ──


def test_several_measurements_in_turn_each_with_the_same_template(
        qapp, new_window, measurements, boxes, raised, monkeypatch, tmp_path):
    first = measurements.make('day_1', scale=1.0)
    keys = _signal_keys(new_window, qapp, first, measurements.dbc)
    config = _template(keys, first, measurements.dbc, 10.0)
    days = [first, measurements.make('day_2', scale=2.0), measurements.make('day_3', scale=3.0)]

    window = new_window()
    if measurements.dbc is not None:
        # The database is assigned once, in Databases, as a user does.
        from core.channel_config import ChannelConfig
        window.channel_config = ChannelConfig.from_single_dbc(str(measurements.dbc))
    stores = []
    for day in days:
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, d=day, **k: (str(d), ''))
        window.choose_blf()                       # Open Measurement
        assert window.measurement_path == str(day)
        window.load_data()                        # Decode
        _wait_until_idle(window, qapp)
        assert window.store is not None
        boxes['question'].return_value = QMessageBox.StandardButton.Yes
        _open_configuration(window, monkeypatch, tmp_path, config, 'template')
        qapp.processEvents()

        assert window.measurement_path == str(day)
        assert all(window.store is not earlier for earlier in stores)
        if stores and measurements.kind == 'mf4' and sys.platform == 'win32':
            # The day before is let go: Windows moves no file a program holds.
            before = days[len(stores) - 1]
            before.replace(before.with_suffix('.moved'))
            before.with_suffix('.moved').replace(before)
        stores.append(window.store)
        _assert_tabs_as_in(window, config)
        # Values from this day's file, not an earlier one's.
        for key in config['tabs'][0]['signals']:
            series = window.plot_tabs.panels()[0]._items[key['key']].series
            assert series is window.store.get_series(key['key'])

    _no_trouble(boxes, raised, window)
    if measurements.kind == 'csv':
        # The files differ (each day twice the last), and each day's plot shows its own.
        first_values = [float(store.get_series(keys[1]).numpy_values()[5]) for store in stores]
        assert first_values[0] != first_values[1] != first_values[2]
