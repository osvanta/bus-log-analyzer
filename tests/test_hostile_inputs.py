# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
Files from someone else, damaged or made to hurt, are refused or cut down to
size, never let loose on the window: configurations, last sessions, formula
libraries, map files, measurements with impossible sizes or values, and the
labels a database brings into an export.

Each test is one way the app could be made to freeze, run out of memory or
raise in the middle of a load; found by the break tests and the release
review of December 2026.
"""
from __future__ import annotations

import array
import csv
import json
import os
import sqlite3
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from core.signal_store import SignalSeries


def _series(name: str, timestamps, values, labels=None) -> SignalSeries:
    series = SignalSeries(
        channel=1, message_name=f'{name}Msg', message_id=1, signal_name=name, unit='',
        timestamps=array.array('d', timestamps), values=array.array('d', values))
    if labels is not None:
        series.raw_values = list(labels)
        series.has_labels = True
    return series


# ── Configurations ───────────────────────────────────────────────────────


def test_a_configuration_with_too_many_tabs_and_markers_is_cut_and_says_so():
    from gui import configuration
    data = {'tabs': [{'name': f'T{i}'} for i in range(configuration.MAX_TABS + 30)],
            'markers': [{'time': float(i)} for i in range(configuration.MAX_MARKERS + 5)],
            'current_tab': configuration.MAX_TABS + 10}
    notes: list[str] = []

    cut = configuration.parse(json.dumps(data), notes)

    assert len(cut['tabs']) == configuration.MAX_TABS
    assert cut['tabs'][-1]['name'] == f'T{configuration.MAX_TABS - 1}'
    assert len(cut['markers']) == configuration.MAX_MARKERS
    assert any(f'{configuration.MAX_TABS + 30:,} tabs' in note for note in notes)
    assert any('markers' in note for note in notes)
    # A configuration within the limits is not touched, and says nothing.
    notes.clear()
    configuration.parse(json.dumps({'tabs': [{'name': 'A'}], 'markers': []}), notes)
    assert notes == []


def test_a_tab_opens_at_most_so_many_views():
    from gui import configuration
    views = [{'view': 'xy'}] * (configuration.MAX_VIEWS_PER_TAB + 10)

    cut = configuration.parse(json.dumps({'tabs': [{'xy_views': views}]}))

    assert len(cut['tabs'][0]['xy_views']) == configuration.MAX_VIEWS_PER_TAB


def test_a_file_too_large_or_not_text_is_refused_before_it_is_read(tmp_path, monkeypatch):
    from gui import configuration
    big = tmp_path / 'big.json'
    big.write_text('{"tabs": []}' + ' ' * 200, encoding='utf-8')
    monkeypatch.setattr(configuration, 'MAX_FILE_BYTES', 100)
    with pytest.raises(configuration.ConfigurationError, match='too large'):
        configuration.read_file(big)
    monkeypatch.undo()

    binary = tmp_path / 'utf16.json'
    binary.write_text('{"tabs": []}', encoding='utf-16')
    with pytest.raises(configuration.ConfigurationError, match='not text'):
        configuration.read_file(binary)

    # A byte order mark, as Notepad once wrote, is read past.
    bom = tmp_path / 'bom.json'
    bom.write_bytes('﻿{"step_lines": true}'.encode('utf-8'))
    assert configuration.read_file(bom)['step_lines'] is True


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    from gui.main_window import MainWindow

    monkeypatch.setattr(MainWindow, '_settings_folder', staticmethod(lambda: tmp_path))
    w = MainWindow('Osvanta Bus Log Analyzer', '00.00.99')
    yield w
    w.hide()
    w.deleteLater()
    qapp.processEvents()


def test_the_log_panels_keep_a_bounded_number_of_lines(window):
    from gui.main_window import LOG_PANEL_MAX_LINES
    assert window.log_box.document().maximumBlockCount() == LOG_PANEL_MAX_LINES
    assert window.diagnostics_box.document().maximumBlockCount() == LOG_PANEL_MAX_LINES


def test_many_missing_signals_are_told_in_a_few_lines(window):
    from gui.main_window import MISSING_SIGNALS_NAMED
    from tests.conftest import make_store_with_named_signals
    window.store = make_store_with_named_signals(
        {'Speed': (np.arange(10.0), np.arange(10.0))})
    present = window.store.all_keys()[0]
    missing = [f'CH1::GoneMsg::Gone{i}' for i in range(MISSING_SIGNALS_NAMED + 25)]

    window.add_signals_to_plot([present, *missing])

    lines = [line for line in window.log_box.toPlainText().splitlines()
             if line.startswith('Signal not found')]
    assert len(lines) == MISSING_SIGNALS_NAMED + 1
    assert lines[0] == f'Signal not found: {missing[0]}'
    assert lines[-1] == 'Signal not found: 25 more'
    assert present in window.plot_panel.plotted_keys()


def test_a_path_that_does_not_answer_is_given_up_on(monkeypatch):
    from gui.main_window import path_answers
    monkeypatch.setattr(Path, 'exists', lambda self: time.sleep(3) or True)
    started = time.perf_counter()

    assert path_answers('//192.0.2.1/share/run.mf4', wait_s=0.2) is None
    assert time.perf_counter() - started < 1.5
    monkeypatch.undo()
    assert path_answers(__file__) is True
    assert path_answers(__file__ + '.not-there') is False


def test_a_configuration_on_a_share_that_does_not_answer_warns_at_once(
        window, monkeypatch, tmp_path):
    import gui.main_window as main_window
    warned = []
    monkeypatch.setattr(main_window, 'path_answers', lambda path, wait_s=3.0: None)
    monkeypatch.setattr(main_window.QMessageBox, 'warning',
                        staticmethod(lambda *args: warned.append(args[1])))
    loads = []
    monkeypatch.setattr(window, 'load_data', lambda *args, **kwargs: loads.append(args))

    window._apply_configuration({'measurement_path': '//192.0.2.1/share/run.csv'},
                                str(tmp_path / 'c.json'))

    assert warned == ['Measurement file not reachable']
    assert loads == []


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows refuses to delete an open file')
def test_a_repaired_copy_goes_when_the_measurement_is_let_go(window, monkeypatch, tmp_path):
    temp = tmp_path / 'temp'
    temp.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(temp))
    copy = temp / 'osvanta_recovered_abc.mf4'
    copy.write_bytes(b'\0' * 64)
    other = temp / 'osvanta_crash.log'
    other.write_bytes(b'keep')

    window._release_store()

    assert not copy.exists() and other.exists()


def test_opening_measurement_info_again_replaces_the_dialog(window, monkeypatch):
    from gui import measurement_info
    from tests.conftest import make_store_with_named_signals
    window.store = make_store_with_named_signals({'Speed': (np.arange(3.0), np.arange(3.0))})
    monkeypatch.setattr(window, '_measurement_file', lambda: 'run.mf4')
    monkeypatch.setattr(window, '_read_measurement_info',
                        lambda: measurement_info.read_file_info(__file__)
                        if hasattr(measurement_info, 'read_file_info') else None)
    monkeypatch.setattr(measurement_info.MeasurementInfoDialog, '__init__',
                        _plain_dialog_init, raising=True)

    window.show_measurement_info()
    first = window._info_dialog
    window.show_measurement_info()

    assert window._info_dialog is not first
    assert not first.isVisible()


def _plain_dialog_init(self, info, store, channel_config, parent):
    from PySide6.QtWidgets import QDialog
    QDialog.__init__(self, parent)


# ── Plotting impossible values ────────────────────────────────────────────


@pytest.fixture()
def raised(monkeypatch):
    """Exceptions Qt hands to sys.excepthook from paint and slot code."""
    seen = []
    monkeypatch.setattr(sys, 'excepthook', lambda *info: seen.append(info[1]))
    return seen


@pytest.mark.parametrize('mode', ['normal', 'stacked', 'multi_axis'])
def test_infinite_and_extreme_values_fit_and_draw(qapp, raised, mode):
    from gui.plot_widget import PlotPanel
    t = np.linspace(0.0, 10.0, 500)
    step = np.arange(t.size)
    bad_time = t.copy()
    bad_time[5] = np.inf
    far_time = t.copy()
    far_time[0], far_time[-1] = -1.7e308, 1.7e308   # finite, but no axis spans them
    panel = PlotPanel()
    panel.resize(800, 500)
    panel.show()
    if mode == 'stacked':
        panel.set_stacked(True)
    elif mode == 'multi_axis':
        panel.set_multi_axis(True)
    for name, ts, vs in (
            ('Inf', t, np.where(step % 50 == 0, np.inf, np.sin(t))),
            ('NegInf', t, np.where(step % 70 == 0, -np.inf, np.cos(t))),
            ('Huge', t, np.where(step % 2 == 0, 1e300, -1e300)),
            ('Largest', t, np.where(step % 2 == 0, 1.7e308, -1.7e308)),
            ('BadTime', bad_time, np.sin(t)),
            ('FarTime', far_time, np.sin(t))):
        panel.add_series(name, _series(name, ts, vs))
    try:
        panel.fit_to_window()
        panel.fit_vertical()
        qapp.processEvents()
        panel.grab()
        assert raised == []
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


def test_zooming_out_past_any_measurement_still_draws(qapp, raised):
    from gui.plot_widget import PlotPanel
    t = np.linspace(0.0, 10.0, 5000)
    panel = PlotPanel()
    panel.resize(800, 500)
    panel.show()
    panel.add_series('S', _series('S', t, np.sin(t)))
    try:
        panel.fit_to_window()
        qapp.processEvents()
        panel.show_time_range(-1e31, 1e31)
        qapp.processEvents()
        panel.grab()
        assert raised == []
        # Back in, the curve is down-sampled as usual again.
        panel.fit_to_window()
        qapp.processEvents()
        panel.grab()
        assert raised == []
        curve = panel._items['S'].curve
        assert curve.opts['autoDownsample'] is True
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


# ── Formulas ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize('formula', [
    '+'.join(['`a`'] * 5000),          # a sum of thousands of terms
    '-' * 5000 + '`a`',                # nested thousands deep
])
def test_a_formula_too_deep_to_read_is_refused_like_any_bad_formula(formula):
    from core.calculated_signals import CalculatedSignalError, parse_formula
    with pytest.raises(CalculatedSignalError, match='too long or nested too deeply'):
        parse_formula(formula)


def test_a_formula_library_that_is_not_utf8_or_too_deep_is_refused(tmp_path):
    from core.calculated_signals import CalculatedSignalError
    from core.formula_library import load_formula_library
    utf16 = tmp_path / 'utf16.json'
    utf16.write_text(json.dumps({'formulas': []}), encoding='utf-16')
    with pytest.raises(CalculatedSignalError, match='not UTF-8'):
        load_formula_library(utf16)
    deep = tmp_path / 'deep.json'
    deep.write_text('[' * 100_000 + ']' * 100_000, encoding='utf-8')
    with pytest.raises(CalculatedSignalError):
        load_formula_library(deep)


# ── Map files ────────────────────────────────────────────────────────────


PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 20


def _map(path: Path, rows, bounds: str | None = None) -> str:
    db = sqlite3.connect(str(path))
    if bounds is not None:
        db.execute('CREATE TABLE metadata (name TEXT, value TEXT)')
        db.execute("INSERT INTO metadata VALUES ('bounds', ?)", (bounds,))
    db.execute('CREATE TABLE tiles (zoom_level, tile_column, tile_row, tile_data BLOB)')
    db.executemany('INSERT INTO tiles VALUES (?, ?, ?, ?)', rows)
    db.commit()
    db.close()
    return str(path)


@pytest.mark.parametrize('rows', [
    [(-1, 0, 0, PNG)],
    [(2000, 0, 0, PNG)],
    [('x', 0, 0, PNG)],
    [(None, 0, 0, PNG)],
    [(3, None, 0, PNG)],
    [(3, 'a', 'b', PNG)],
], ids=['zoom -1', 'zoom 2000', 'zoom text', 'zoom null', 'column null', 'column text'])
def test_a_damaged_map_file_is_refused_with_a_reason(tmp_path, rows):
    from core import map_tiles
    path = _map(tmp_path / 'damaged.mbtiles', rows)
    with pytest.raises(map_tiles.MapFileError):
        map_tiles.MapFile(path)


@pytest.mark.parametrize('zoom', [-1, 2000])
def test_a_map_of_impossible_zoom_is_refused_even_when_it_states_its_area(tmp_path, zoom):
    # With its area stated, it opened, then failed at every redraw.
    from core import map_tiles
    path = _map(tmp_path / 'zoom.mbtiles', [(zoom, 0, 0, PNG)], bounds='5.0,45.0,15.0,55.0')
    with pytest.raises(map_tiles.MapFileError, match='zoom'):
        map_tiles.MapFile(path)


# ── Exports ──────────────────────────────────────────────────────────────


def test_text_a_spreadsheet_would_run_is_exported_as_text(tmp_path):
    from openpyxl import load_workbook
    from core.export import ExportService
    labelled = _series('State', [0.0, 1.0, 2.0], [0.0, 1.0, 2.0],
                       labels=['=HYPERLINK("http://example.invalid")', '+1', 'Normal'])
    named = _series('=1+2', [0.0, 1.0, 2.0], [-1.0, 0.0, 1.0])

    csv_path = tmp_path / 'out.csv'
    ExportService.export_series_to_csv([labelled, named], csv_path)
    with csv_path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ['Time', 'State', "'=1+2"]
    assert [row[1] for row in rows[1:]] == ["'=HYPERLINK(\"http://example.invalid\")",
                                           "'+1", 'Normal']
    assert [row[2] for row in rows[1:]] == ['-1.0', '0.0', '1.0']   # numbers stay numbers

    xlsx_path = tmp_path / 'out.xlsx'
    ExportService.export_series_to_excel([labelled, named], xlsx_path)
    sheet = load_workbook(xlsx_path).active
    header = [cell for cell in sheet[1]]
    first = [cell for cell in sheet[2]]
    assert (header[2].value, header[2].data_type) == ('=1+2', 's')
    assert (first[1].value, first[1].data_type) == ('=HYPERLINK("http://example.invalid")', 's')
    assert first[2].data_type == 'n'


def test_a_csv_export_of_too_many_rows_is_refused_and_a_large_one_asks(
        window, monkeypatch, tmp_path):
    import gui.main_window as main_window
    from core.export import ExportService
    told = []
    monkeypatch.setattr(main_window.QMessageBox, 'warning',
                        staticmethod(lambda *args: told.append(args[1])))
    monkeypatch.setattr(main_window.QMessageBox, 'question',
                        staticmethod(lambda *args: told.append(args[1])
                                     or main_window.QMessageBox.StandardButton.No))
    written = []
    monkeypatch.setattr(ExportService, 'export_series_to_csv',
                        staticmethod(lambda *args, **kwargs: written.append(args)))
    series = [_series('S', np.arange(100.0), np.arange(100.0))]

    monkeypatch.setattr(main_window, 'CSV_MOST_ROWS', 50)
    assert window._write_export_csv(series, tmp_path / 'a.csv') is False
    monkeypatch.setattr(main_window, 'CSV_MOST_ROWS', 1000)
    monkeypatch.setattr(main_window, 'CSV_ASK_ROWS', 50)
    assert window._write_export_csv(series, tmp_path / 'b.csv') is False
    monkeypatch.setattr(main_window, 'CSV_ASK_ROWS', 1000)
    assert window._write_export_csv(series, tmp_path / 'c.csv') is True

    assert told == ['Too many rows', 'Large export']
    assert len(written) == 1


# ── Views ────────────────────────────────────────────────────────────────


def test_a_residency_map_has_at_most_so_many_cells_a_side():
    from core import residency
    t = np.linspace(0.0, 10.0, 2000)
    x, y = _series('X', t, np.sin(t) * 100), _series('Y', t, np.cos(t) * 100)

    grid = residency.residency(x, y, None, 1e-9, list(np.linspace(-100, 100, 5001)))

    assert len(grid.x_edges) - 1 <= residency.MOST_CELLS
    assert len(grid.y_edges) - 1 <= residency.MOST_CELLS
    assert grid.y_edges[0] == -100 and grid.y_edges[-1] == 100


def test_wildcards_cost_no_more_than_the_name_is_long():
    from gui.signal_tree import search_pattern
    # A run of stars before a letter no name has: one regular expression
    # tried every way of placing them, a quarter of a second for a name.
    pattern = search_pattern('******q')
    started = time.perf_counter()
    for _ in range(20):
        assert not pattern.search('a' * 35)
    assert time.perf_counter() - started < 0.2
    assert search_pattern('veh*speed').search('WheelBasedVehicleSpeed')
    assert search_pattern('e?g*e').search('EngineSpeed')
    assert not search_pattern('speed*veh').search('WheelBasedVehicleSpeed')


def test_a_damaged_panel_layout_is_used_as_far_as_it_goes(qapp):
    from PySide6.QtWidgets import QLabel
    from gui.panel_area import PanelArea, clean_layout, layout_keys
    damaged = [
        {'tree': {'split': 'row', 'sizes': [1, -1], 'children': [{'panels': ['plot']},
                                                                {'panels': ['table']}]}},
        {'tree': {'split': 'row', 'sizes': [1e400, 'x'], 'children': [{'panels': ['plot']},
                                                                     {'panels': ['table']}]}},
        {'tree': {'panels': 5}},
        {'tree': {'children': 5}},
        {'tree': {'panels': ['plot']}, 'windows': [{'panels': ['table'], 'rect': ['a', 0, 1, 1]}]},
        {'tree': {'panels': ['plot']}, 'windows': [{'panels': ['table'], 'rect': [0, 0, 1e20, 1]}]},
        {'tree': {'panels': ['plot']}, 'windows': [{'panels': [['x']], 'rect': [0, 0, 1, 1]}]},
        {'tree': {'panels': ['plot', 'table', 'table']}},
    ]
    for layout in damaged:
        area = PanelArea()
        area.add('plot', QLabel('p'), 'Plot', closable=False)
        area.add('table', QLabel('t'), 'Table')
        area.restore_layout(layout)
        layout_keys(layout)
        area.deleteLater()
    twice = clean_layout({'tree': {'split': 'row', 'sizes': [0.5, 0.5], 'children': [
        {'panels': ['plot', 'table', 'table']}, {'panels': ['table']}]}})
    assert twice == {'tree': {'panels': ['plot', 'table']}}
    qapp.processEvents()


def test_closed_views_let_go_of_the_last_measurement(qapp):
    from gui.plot_widget import PlotPanel
    t = np.linspace(0.0, 10.0, 100)
    panel = PlotPanel()
    try:
        panel.add_series('A', _series('A', t, np.sin(t)))
        panel.add_series('B', _series('B', t, np.cos(t)))
        panel.set_xy_view(True)
        view = next(iter(panel.xy_views().values()))
        assert view._signals
        panel.clear_all()
        assert view._signals == {}
        panel.add_series('A', _series('A', t, np.sin(t)))
        panel.set_xy_view(False)
        panel.refresh_decoded()
        assert view._signals == {}
    finally:
        panel.deleteLater()
        qapp.processEvents()


def test_measurement_info_reads_no_samples_for_the_duration():
    from gui.measurement_info import _store_span

    class Store:
        def time_bounds(self):
            return 0.0, 12.5

        def all_keys(self):
            raise AssertionError('every signal read on the window thread')

    assert _store_span(Store()) == 12.5


# ── Measurements ─────────────────────────────────────────────────────────


def test_a_compressed_block_cannot_claim_more_than_it_can_inflate_to(tmp_path):
    from asammdf import MDF, Signal
    from core.asammdf_guard import _DEFLATE_MOST, install
    install()
    path = tmp_path / 'dz.mf4'
    t = np.arange(5000, dtype=np.float64) * 0.01
    mdf = MDF(version='4.10')
    mdf.append([Signal(np.sin(t), t, name='S')], comment='')
    mdf.save(path, overwrite=True, compression=1)
    mdf.close()
    raw = bytearray(path.read_bytes())
    dz = raw.index(b'##DZ')
    cg = raw.index(b'##CG')
    struct.pack_into('<Q', raw, dz + 32, 1 << 40)      # inflates to a terabyte, it says
    struct.pack_into('<Q', raw, cg + 80, 1 << 36)      # and holds 2^36 records
    lying = tmp_path / 'lying.mf4'
    lying.write_bytes(bytes(raw))

    mdf = MDF(lying)
    try:
        group = mdf.groups[0]
        packed = sum(block.compressed_size for block in group.get_data_blocks())
        record = group.channel_group.samples_byte_nr + group.channel_group.invalidation_bytes_nr
        assert group.channel_group.cycles_nr <= packed * _DEFLATE_MOST // record
    finally:
        mdf.close()

    # The honest file is read whole.
    mdf = MDF(path)
    try:
        assert len(mdf.get('S').samples) == 5000
    finally:
        mdf.close()


def test_a_frame_longer_than_can_fd_allows_is_cut_when_converted(tmp_path):
    can = pytest.importorskip('can')
    from core import converter
    frames = [can.Message(timestamp=1.0 + i * 0.01, arbitration_id=0x100, is_fd=True,
                          data=bytes(range(64)), channel=1) for i in range(3)]
    # A text log can hold a longer line, which python-can's reader takes.
    frames[1].data = bytearray(range(64)) + bytearray([1, 2])
    writer = converter._writer(tmp_path / 'out.mf4')
    for frame in frames:
        writer.on_message_received(frame)
    writer.stop()

    read = list(can.MF4Reader(str(tmp_path / 'out.mf4')))
    assert [bytes(frame.data) for frame in read] == [bytes(range(64))] * 3


def test_a_signal_with_no_finite_value_draws_without_crashing(qapp, raised):
    # pyqtgraph wrote past its line buffer for a curve with gaps and not one
    # finite point to draw, and Windows ended the application (the release
    # test of December 2026, on a 200,000-sample signal of NaN).
    from gui.plot_widget import PlotPanel
    t = np.arange(40_000) * 0.001
    half = np.where(t < 20.0, np.sin(t), np.nan)
    panel = PlotPanel()
    panel.resize(900, 500)
    panel.show()
    panel.add_series('AllNan', _series('AllNan', t, np.full(t.size, np.nan)))
    panel.add_series('AllInf', _series('AllInf', t, np.full(t.size, np.inf)))
    panel.add_series('HalfNan', _series('HalfNan', t, half))
    try:
        for step in (True, False):
            panel.set_step_lines(step)
            panel.fit_to_window()
            qapp.processEvents()
            panel.grab()
            panel.show_time_range(25.0, 35.0)     # only the NaN half of HalfNan
            qapp.processEvents()
            panel.grab()
        assert raised == []
        # Zoomed back, the finite half is drawn again.
        panel.show_time_range(0.0, 15.0)
        qapp.processEvents()
        panel.grab()
        assert panel._items['HalfNan'].curve.curve.isVisible()
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


def test_an_error_while_drawing_part_of_a_curve_never_leaves_the_paint(qapp, raised, monkeypatch):
    # An error let out of a Qt paint override ended the application with an
    # access violation (release test, December 2026): the curve is drawn
    # whole by pyqtgraph's own paint instead, which reports and skips it.
    import gui.plot_painting as plot_painting
    from gui.plot_widget import PlotPanel

    def broken(*_args):
        raise IndexError('a connect mask of another length')

    monkeypatch.setattr(plot_painting, '_paint_part', broken)
    t = np.linspace(0.0, 10.0, 2000)
    panel = PlotPanel()
    panel.resize(800, 500)
    panel.show()
    panel.add_series('S', _series('S', t, np.sin(t)))
    try:
        panel.fit_to_window()
        qapp.processEvents()
        panel.repaint()
        panel.grab()
        assert raised == []
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


def test_far_zoom_then_multi_axis_with_random_bits_draws(qapp, window, raised, tmp_path):
    # The release test's sequence that ended the application: a decoded MF4
    # of random bit patterns beside another signal; plot, zoom out past any
    # measurement, clear, then Multi-Axis. This file does not bring the
    # crash back without the fix (the break-test file did); the test above
    # holds the fix itself. This one keeps the sequence working end to end.
    from asammdf import MDF, Signal
    rng = np.random.default_rng(3)
    t = np.arange(200_000) * 0.001
    bits = np.frombuffer(rng.bytes(8 * t.size), dtype=np.float64).copy()   # either sign
    path = tmp_path / 'wild.mf4'
    mdf = MDF(version='4.10')
    mdf.append([Signal(np.full(t.size, 5e-324), t, name='Tiny'),
                Signal(bits, t, name='Bits')], comment='')
    mdf.save(path, overwrite=True)
    mdf.close()
    window.resize(1400, 850)
    window.show()
    window.measurement_path = window.blf_path = str(path)
    window.load_data()
    deadline = time.monotonic() + 60
    while window._thread is not None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    keys = sorted(window.store.all_keys())
    for mode in ('normal', 'multi_axis'):
        window.clear_plot()
        window._set_plot_type(mode)
        window.add_signals_to_plot(keys)
        window.plot_panel.fit_to_window()
        qapp.processEvents()
        window.plot_panel.grab()
        window.plot_panel.show_time_range(-1e31, 1e31)
        qapp.processEvents()
        window.plot_panel.grab()
    assert raised == []
