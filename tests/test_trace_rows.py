# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""The Trace's rows are written when first shown, and its columns fitted
without measuring every cell again: a step of the Trace (Cursor 1 moved to
another part of the file) took 0.35 s for 5,000 rows of which forty are seen.

Nothing here times anything. Each test counts work (rows written, cells
measured, tables rebuilt), so it holds on a slow PC as on a fast one.
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt

from core.bus_types import channel_label
from core.trace_differences import window_differences
from tests.test_trace_differences import _store
from tests.test_trace_query import FORMATS, load, logs  # noqa: F401

COUNT = 12_000


@pytest.fixture()
def big(qapp, tmp_path):
    """12,000 frames of seven IDs, their data all different, in a Trace
    shown 900 x 500."""
    from gui.raw_frame_dialog import RawFrameDialog

    rng = np.random.default_rng(11)
    store = _store(np.arange(COUNT) * 0.001, [1 + n % 2 for n in range(COUNT)],
                   [0x100 + n % 7 for n in range(COUNT)],
                   rows=rng.integers(0, 256, (COUNT, 8)),
                   lengths=[1 + n % 8 for n in range(COUNT)])
    dialog = RawFrameDialog(store, settings_path=tmp_path / 'settings.json')
    dialog.resize(900, 500)
    dialog.show()
    qapp.processEvents()
    yield dialog
    dialog.close()
    dialog.deleteLater()
    store.close()


def _written(dialog) -> int:
    """Rows of the table whose cells have been worked out."""
    tree = dialog.tree
    return sum(tree.topLevelItem(row)._rows is None
               for row in range(tree.topLevelItemCount()))


def _expected_rows(store, indices, previous):
    """What each row shows, worked out here the plain way, cell by cell.

    An error frame is named so, with no ID, length or direction where the
    logger recorded none; a remote frame asks for data and carries none.
    Neither opens."""
    from core.raw_frame_store import FLAG_ERROR, FLAG_REMOTE

    delta, changed = window_differences(store, previous, indices)
    flags = np.frombuffer(store.flags, dtype=np.uint8)
    rows = []
    for position, rec in enumerate(store.get_window(indices)):
        error = bool(flags[indices[position]] & FLAG_ERROR)
        remote = bool(flags[indices[position]] & FLAG_REMOTE) and not error
        data = rec.data[:rec.dlc]
        marks = ''.join('1' if c else '0' for c in changed[position, :len(data)])
        texts = [f'{rec.time_s:.6f}',
                 '' if np.isnan(delta[position]) else f'{delta[position] * 1000:.3f}',
                 channel_label(rec.channel_key),
                 f'{rec.arbitration_id:X}',
                 rec.frame_name or ('(decoded)' if rec.decoded else '(unmatched)'),
                 rec.direction,
                 str(rec.dlc),
                 ' '.join(f'{b:02X}' for b in data)]
        if error:
            texts[3] = f'{rec.arbitration_id:X}' if rec.arbitration_id else ''
            texts[4] = 'Error frame'
            texts[5] = '' if rec.direction == 'Unknown' else rec.direction
            texts[6] = str(rec.dlc) if rec.dlc else ''
        if remote:
            texts[7] = 'Remote request'
            marks = ''
        rows.append((texts, marks if '1' in marks else None,
                     rec.decoded and not (error or remote)))
    return rows


# ── Rows are written when first shown, and read as they always did ───────

def test_a_step_writes_only_the_rows_it_needs(big, qapp):
    from gui.raw_frame_dialog import _WINDOW

    big._set_window(6_000)
    qapp.processEvents()
    tree = big.tree
    assert tree.topLevelItemCount() == _WINDOW
    # Written: the rows on screen and the few measured for the column widths.
    assert _written(big) < 200
    # A row far down the table is not written until asked for, and then
    # reads as its frame.
    far = tree.topLevelItem(4_000)
    assert far._rows is not None
    # Its frame is known without writing it (the Trace finds rows by it).
    assert far.data(0, Qt.ItemDataRole.UserRole) == 6_000 + 4_000
    assert far._rows is not None
    assert far.text(0) == f'{(6_000 + 4_000) * 0.001:.6f}'
    assert far._rows is None
    assert far.data(0, Qt.ItemDataRole.UserRole) == 6_000 + 4_000


@pytest.mark.parametrize('fmt', FORMATS)
def test_every_row_reads_as_before_in_every_format(qapp, logs, fmt):  # noqa: F811
    from gui.raw_frame_dialog import (_CHANGED_ROLE, _COL, _DELTA, _OPENS,
                                      RawFrameDialog)

    store = load(logs, fmt)
    dialog = RawFrameDialog(store)
    try:
        dialog.show()
        qapp.processEvents()
        tree = dialog.tree
        count = tree.topLevelItemCount()
        assert count == min(len(store), 5_000)
        expected = _expected_rows(store, list(range(count)), dialog._previous.previous)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        opened = 0
        for row, (texts, marks, decoded) in enumerate(expected):
            item = tree.topLevelItem(row)
            assert [item.text(col) for col in range(_COL)] == texts, row
            assert item.data(7, _CHANGED_ROLE) == marks, row
            assert item.data(0, Qt.ItemDataRole.UserRole) == row
            assert item.textAlignment(_DELTA) == right
            # A decoded frame has its arrow and no row under it until opened.
            assert (item.childIndicatorPolicy() == _OPENS) == decoded, row
            assert item.childCount() == 0
            opened += decoded
        assert opened, 'the log decodes some frames'
    finally:
        dialog.close()
        dialog.deleteLater()


def test_an_opened_frame_shows_its_signals_once(qapp, logs):  # noqa: F811
    from gui.raw_frame_dialog import _NAME, _OPENS, RawFrameDialog

    dialog = RawFrameDialog(load(logs, 'asc'))
    try:
        dialog.show()
        qapp.processEvents()
        tree = dialog.tree
        item = next(tree.topLevelItem(row) for row in range(tree.topLevelItemCount())
                    if tree.topLevelItem(row).childIndicatorPolicy() == _OPENS)
        item.setExpanded(True)
        names = [item.child(n).text(_NAME) for n in range(item.childCount())]
        assert names and '…' not in names
        assert item.childIndicatorPolicy() != _OPENS
        item.setExpanded(False)
        item.setExpanded(True)
        assert [item.child(n).text(_NAME) for n in range(item.childCount())] == names
    finally:
        dialog.close()
        dialog.deleteLater()


#: The formats that record error and remote frames.
SPECIAL_FORMATS = ['asc', 'blf', 'mf4', 'trc']


def _write_special_trc(path):
    """The frames of the other formats' files, and after Battery at 1 s and
    2 s an error frame and a remote frame asking for Battery's ID, as a PEAK
    trace 2.1 records them."""
    import datetime as dt
    from tests.test_trace_query import frames

    start = (dt.datetime(2024, 1, 15, 10) - dt.datetime(1899, 12, 30)).total_seconds() / 86400
    lines = [';$FILEVERSION=2.1', f';$STARTTIME={start:.10f}', ';$COLUMNS=N,O,T,B,I,d,R,L,D',
             ';', ';   made by the test suite', ';']
    for t, channel, arb_id, ext, data in frames():
        text = f'{arb_id:08X}' if ext else f'{arb_id:04X}'
        lines.append(f'{len(lines):>8} {t * 1000:>13.3f} DT {channel} {text} Rx - 8 '
                     + ' '.join(f'{b:02X}' for b in data))
        if arb_id == 0x100 and t in (1.0, 2.0):
            lines.append(f'{len(lines):>8} {(t + 0.0005) * 1000:>13.3f} ER 1         - Rx -  5'
                         '    04 00 02 00 00')
            lines.append(f'{len(lines):>8} {(t + 0.0007) * 1000:>13.3f} RR 1      0100 Rx -  2')
    path.write_bytes(('\r\n'.join(lines) + '\r\n').encode('latin-1'))


def _write_rtr_csv(path):
    """The same frames as a CANedge CSV, with its RTR column: a CSV log
    records remote frames, and no error frames."""
    from tests.test_trace_query import frames

    lines = ['TimestampEpoch;BusChannel;ID;IDE;DLC;DataLength;Dir;EDL;BRS;ESI;RTR;DataBytes']
    for t, channel, arb_id, ext, data in frames():
        lines.append(f'{1_700_000_000 + t:.6f};{channel};{arb_id:X};{int(ext)};8;8;0;0;0;0;0;'
                     f'{data.hex()}')
        if arb_id == 0x100 and t in (1.0, 2.0):
            lines.append(f'{1_700_000_000 + t + 0.0007:.6f};1;100;0;2;2;0;0;0;0;1;')
    path.write_text('\n'.join(lines) + '\n', encoding='ascii')


@pytest.fixture(scope='module')
def special_stores(tmp_path_factory):
    """Each format's file with two error and two remote frames (a CSV, two
    remote frames only), loaded."""
    import can
    from core.channel_config import ChannelConfig
    from core.converter import ConvertJob, convert
    from gui.load_worker import LoadWorker
    from tests.test_trace_query import DBC, _write_asc_blf

    folder = tmp_path_factory.mktemp('trace_special')
    dbc = folder / 'trace.dbc'
    dbc.write_text(DBC, encoding='ascii')
    paths = {fmt: folder / f'log.{fmt}' for fmt in SPECIAL_FORMATS + ['csv']}
    _write_asc_blf(paths['asc'], can.ASCWriter, True)
    _write_asc_blf(paths['blf'], can.BLFWriter, True)
    convert(ConvertJob([paths['asc']], paths['mf4']))
    _write_special_trc(paths['trc'])
    _write_rtr_csv(paths['csv'])
    stores = {}
    for fmt, path in paths.items():
        worker = LoadWorker(str(path), ChannelConfig.from_single_dbc(str(dbc)))
        loaded, failures = [], []
        worker.finished.connect(loaded.append)
        worker.failed.connect(failures.append)
        worker.run()
        assert not failures, failures
        stores[fmt] = loaded[0].raw_frame_store
    yield stores
    for store in stores.values():
        store.close()


@pytest.mark.parametrize('fmt', SPECIAL_FORMATS)
def test_error_and_remote_frames_read_as_what_they_are(qapp, special_stores, fmt):
    # An error frame read "(unmatched)", ID 0, direction Unknown, length 0;
    # a remote frame showed zero bytes it never carried.
    from core.raw_frame_store import FLAG_ERROR, FLAG_REMOTE
    from gui.raw_frame_dialog import (_CHANGED_ROLE, _DATA, _DIR, _DLC, _ID, _NAME,
                                      _OPENS, RawFrameDialog)

    store = special_stores[fmt]
    flags = np.frombuffer(store.flags, dtype=np.uint8)
    dialog = RawFrameDialog(store)
    try:
        dialog.show()
        qapp.processEvents()
        tree = dialog.tree
        errors, remote = [], []
        for row in range(tree.topLevelItemCount()):
            item = tree.topLevelItem(row)
            kind = flags[item.data(0, Qt.ItemDataRole.UserRole)]
            if kind & FLAG_ERROR:
                errors.append(item)
            elif kind & FLAG_REMOTE:
                remote.append(item)
        assert len(errors) == len(remote) == 2
        for item in errors:
            # Alone, or followed by the kind of error where the log records
            # it: tests/test_error_frame_kinds.py.
            assert item.text(_NAME).split(':')[0] == 'Error frame'
            assert item.text(_ID) == '' and item.text(_DLC) == ''
            assert item.text(_DIR) in ('', 'Rx', 'Tx')
            assert item.childIndicatorPolicy() != _OPENS
        for item in remote:
            assert item.text(_ID) == '100'
            assert item.text(_DATA) == 'Remote request'
            assert item.data(_DATA, _CHANGED_ROLE) is None
            assert item.childIndicatorPolicy() != _OPENS
        # The words fit their column as Qt fits them.
        assert _widths(dialog) == _qt_widths(dialog)
    finally:
        dialog.close()
        dialog.deleteLater()


def test_a_csv_remote_frame_reads_as_a_request(qapp, special_stores):
    from core.raw_frame_store import FLAG_REMOTE
    from gui.raw_frame_dialog import _DATA, _ID, _OPENS, RawFrameDialog

    store = special_stores['csv']
    flags = np.frombuffer(store.flags, dtype=np.uint8)
    dialog = RawFrameDialog(store)
    try:
        dialog.show()
        qapp.processEvents()
        tree = dialog.tree
        remote = [tree.topLevelItem(row) for row in range(tree.topLevelItemCount())
                  if flags[tree.topLevelItem(row).data(0, Qt.ItemDataRole.UserRole)] & FLAG_REMOTE]
        assert len(remote) == 2
        for item in remote:
            # (Its DLC is the length of the bytes the CSV reader read: 0.)
            assert (item.text(_ID), item.text(_DATA)) == ('100', 'Remote request')
            assert item.childIndicatorPolicy() != _OPENS
    finally:
        dialog.close()
        dialog.deleteLater()


def test_a_remote_request_wider_than_any_data_fits_its_column(qapp, tmp_path):
    from core.raw_frame_store import FLAG_REMOTE
    from gui.raw_frame_dialog import _CHANGED_ROLE, _DATA, RawFrameDialog

    count = 50
    flags = [FLAG_REMOTE if n in (20, 30) else 0 for n in range(count)]
    # Whatever bytes a reader leaves under a remote frame, none is "changed".
    rows = [[n] + [0] * 7 for n in range(count)]
    store = _store(np.arange(count) * 0.01, [1] * count, [0x100] * count, flags=flags,
                   rows=rows, lengths=[1] * count)
    dialog = RawFrameDialog(store, settings_path=tmp_path / 'settings.json')
    try:
        dialog.resize(900, 500)
        dialog.show()
        qapp.processEvents()
        assert _widths(dialog) == _qt_widths(dialog)
        for row in (20, 30):
            assert dialog.tree.topLevelItem(row).data(_DATA, _CHANGED_ROLE) is None
        assert dialog.tree.topLevelItem(31).data(_DATA, _CHANGED_ROLE) == '1'
    finally:
        dialog.close()
        dialog.deleteLater()
        store.close()


def test_an_opened_frame_shows_its_values_rounded(qapp, tmp_path):
    # 0.4 x 151 is 60.400000000000006 in floating point, and was shown so.
    from core.dbc_decoder import DBCDecoder
    from core.raw_frame_store import FLAG_DECODED
    from gui.raw_frame_dialog import _DATA, _NAME, _SIGNAL_ROLE, RawFrameDialog

    dbc = tmp_path / 'pedals.dbc'
    dbc.write_text('VERSION ""\n\nNS_ :\n\nBS_:\n\nBU_: ECU\n\n'
                   'BO_ 256 Pedals: 8 ECU\n'
                   ' SG_ Accel : 0|8@1+ (0.4,0) [0|100] "%" Vector__XXX\n'
                   ' SG_ Brake : 8|16@1+ (0.01,0) [0|655.35] "bar" Vector__XXX\n'
                   ' SG_ Temp : 24|8@1+ (0.1,-40) [-40|-14.5] "degC" Vector__XXX\n'
                   ' SG_ Gear : 32|8@1+ (1,0) [0|7] "" Vector__XXX\n'
                   ' SG_ Big : 40|24@1+ (1000,0) [0|1E10] "" Vector__XXX\n\n'
                   'VAL_ 256 Gear 0 "Neutral" 3 "3rd" ;\n', encoding='ascii')
    payload = [151, *(4005).to_bytes(2, 'little'), 133, 3, *(9_999_999).to_bytes(3, 'little')]
    store = _store([0.0], [1], [0x100], flags=[FLAG_DECODED], rows=[payload])
    store.decoder = DBCDecoder(str(dbc))
    dialog = RawFrameDialog(store, settings_path=tmp_path / 'settings.json')
    try:
        dialog.show()
        item = dialog.tree.topLevelItem(0)
        item.setExpanded(True)
        shown = {item.child(n).text(_NAME): item.child(n).text(_DATA)
                 for n in range(item.childCount())}
        assert shown == {'Accel': '60.4 %', 'Brake': '40.05 bar', 'Temp': '-26.7 degC',
                         'Gear': '3rd', 'Big': '9999999000'}
        accel = next(item.child(n) for n in range(item.childCount())
                     if item.child(n).text(_NAME) == 'Accel')
        assert accel.data(_NAME, _SIGNAL_ROLE)[3] == '60.4'      # Colour when… offers this
    finally:
        dialog.close()
        dialog.deleteLater()
        store.close()


def test_every_row_is_one_height(qapp, logs):  # noqa: F811
    # The table is told its rows are equally high, so Qt places a row by its
    # number instead of asking every row above it. That must be true of what
    # it shows: frames, and the signals under an opened frame.
    from gui.raw_frame_dialog import _OPENS, RawFrameDialog

    dialog = RawFrameDialog(load(logs, 'asc'))
    try:
        dialog.resize(900, 500)
        dialog.show()
        tree = dialog.tree
        assert tree.uniformRowHeights()
        tree.setUniformRowHeights(False)        # each row now answers for itself
        item = next(tree.topLevelItem(row) for row in range(tree.topLevelItemCount())
                    if tree.topLevelItem(row).childIndicatorPolicy() == _OPENS)
        item.setExpanded(True)
        qapp.processEvents()
        rows = [tree.topLevelItem(row) for row in range(tree.indexOfTopLevelItem(item) + 1)]
        rows += [item.child(n) for n in range(item.childCount())]
        heights = {tree.visualItemRect(row).height() for row in rows}
        assert item.childCount() and len(heights) == 1 and min(heights) > 0, heights
    finally:
        dialog.close()
        dialog.deleteLater()


def test_rows_not_yet_written_stay_quiet_once_the_measurement_is_closed(big, qapp):
    big._set_window(0)
    qapp.processEvents()
    item = big.tree.topLevelItem(4_500)
    assert item._rows is not None
    big._raw_store.close()
    assert item.text(0) == ''           # nothing to read, and no error


def test_rows_coloured_and_found_are_tinted_when_written(big, qapp):
    from gui.raw_frame_dialog import _NAME

    big.colour_id(0x103, '#f85149')
    big.search_edit.setText('105')
    big._on_filter_changed()
    while big._search is not None:
        big._search_step()
    tree = big.tree
    start = big._win_start
    for row in (3_000, 3_001, 3_002, 3_003, 3_004, 3_005, 3_006):
        item = tree.topLevelItem(row)
        arb_id = 0x100 + (start + row) % 7
        tinted = item.background(0).style() != Qt.BrushStyle.NoBrush
        assert tinted == (arb_id == 0x103), hex(arb_id)
        found = item.background(_NAME).color().name() == '#e3b341'
        assert found == (arb_id == 0x105), hex(arb_id)


# ── Column widths: as Qt fits them, without measuring every cell ─────────

def _qt_widths(dialog) -> list[int]:
    """The width Qt fits each column to, and the width it then has. (The
    last column fills the room left, so only the first shows its fit.)"""
    from gui.raw_frame_dialog import _COL
    tree, header = dialog.tree, dialog.tree.header()
    fitted = [max(tree.sizeHintForColumn(col), header.sectionSizeHint(col)) for col in range(_COL)]
    for col in range(_COL):
        tree.resizeColumnToContents(col)
    return fitted + [header.sectionSize(col) for col in range(_COL)]


def _widths(dialog) -> list[int]:
    from gui.raw_frame_dialog import _COL
    return list(dialog._fitted) + [dialog.tree.header().sectionSize(col) for col in range(_COL)]


@pytest.mark.parametrize('scroll_to', [None, 2_500, 4_999])
def test_columns_are_as_wide_as_qt_fits_them(big, qapp, scroll_to):
    tree = big.tree
    for start in (0, 3_000, COUNT - 5_000):
        big._set_window(start)
        if scroll_to is not None:
            tree.scrollToItem(tree.topLevelItem(scroll_to))
            big._render_window()
        assert _widths(big) == _qt_widths(big), (start, scroll_to)


def test_the_rows_measured_are_the_rows_qt_measures(big, qapp, monkeypatch):
    from gui import raw_frame_dialog
    from gui.raw_frame_dialog import _DATA, _DataDelegate

    asked: list[int] = []

    class Recording(_DataDelegate):
        def sizeHint(self, option, index):
            asked.append(index.row())
            return super().sizeHint(option, index)

    tree = big.tree
    usual = tree.itemDelegateForColumn(_DATA)
    recording = Recording(big)
    for window, scroll_to in ((5_000, None), (5_000, 30), (5_000, 2_500), (5_000, 4_999),
                              (5_000, 4_970), (1_000, None), (1_000, 999), (999, 500),
                              (1_200, 1_199), (40, None), (3, None)):
        monkeypatch.setattr(raw_frame_dialog, '_WINDOW', window)
        big._set_window(0)
        if scroll_to is not None:
            tree.scrollToItem(tree.topLevelItem(scroll_to))
        qapp.processEvents()
        mine = big._measured_rows(tree.topLevelItemCount())
        tree.setItemDelegateForColumn(_DATA, recording)
        tree.executeDelayedItemsLayout()    # a new delegate lays the rows out again
        asked.clear()
        tree.resizeColumnToContents(_DATA)
        tree.setItemDelegateForColumn(_DATA, usual)
        assert mine == asked, (window, scroll_to)       # the same rows, in Qt's order


def test_a_cell_drawn_bold_is_given_its_bold_width(big, qapp):
    # Changed bytes are bold, and a bold text is wider: the column must be
    # fitted to it. Without the highlight it is fitted to the plain text.
    big._set_window(2_000)
    assert _widths(big) == _qt_widths(big)
    big.set_option('highlight_changes', False)
    big._set_window(4_000)
    assert _widths(big) == _qt_widths(big)


def test_the_widest_data_is_found_plain_and_bold(qapp, tmp_path):
    # The widest plain text and the widest bold one are different cells here:
    # 0x100 never changes; 0x200 changes every frame, so it is drawn bold.
    from gui.raw_frame_dialog import _DATA, RawFrameDialog

    count = 2_400
    ids = [0x100 if n % 3 else 0x200 for n in range(count)]
    rows = [[0xDD] * 7 + [0x11] if n % 3 else [0xDD] * 7 + [0x10 + n % 2] for n in range(count)]
    # Far down, past the rows measured, one wider than any: it must not count.
    rows[2_000] = [0xDD] * 8
    ids[2_000] = 0x300
    store = _store(np.arange(count) * 0.001, [1] * count, ids, rows=rows)
    dialog = RawFrameDialog(store, settings_path=tmp_path / 'settings.json')
    try:
        dialog.resize(900, 500)
        dialog.show()
        qapp.processEvents()
        for highlight in (True, False):
            dialog.set_option('highlight_changes', highlight)
            dialog._set_window(0)
            ours = dialog._fitted[_DATA]
            assert ours == max(dialog.tree.sizeHintForColumn(_DATA),
                               dialog.tree.header().sectionSizeHint(_DATA)), highlight
    finally:
        dialog.close()
        dialog.deleteLater()
        store.close()


def test_a_step_asks_qt_for_no_width_it_already_has(big, qapp):
    tree = big.tree
    big._set_window(3_000)
    asked = []
    size_hint = tree.sizeHintForIndex
    tree.sizeHintForIndex = lambda index: (asked.append(index.row()), size_hint(index))[1]
    big._set_window(3_000)              # the same frames again: all known
    # Of the Data cells, all different, the widest plain and the widest bold.
    assert len(asked) <= 2, len(asked)
    widths = _widths(big)
    del tree.sizeHintForIndex
    assert widths == _qt_widths(big)


def test_a_new_font_measures_again(big, qapp):
    tree = big.tree
    big._set_window(3_000)
    font = tree.font()
    font.setPointSizeF(font.pointSizeF() + 5)
    tree.setFont(font)
    big._set_window(3_000)
    assert _widths(big) == _qt_widths(big)


# ── Following Cursor 1 ───────────────────────────────────────────────────

def _time_of_current(dialog):
    index = dialog._current_frame()
    return None if index is None else dialog._frame_time(index)


def test_following_inside_the_frames_loaded_rebuilds_nothing(big, qapp):
    big.follow_button.setChecked(True)
    big._set_window(2_000)
    qapp.processEvents()
    rebuilt = []
    render = big._render_window
    big._render_window = lambda: (rebuilt.append(1), render())[1]
    before = _written(big)
    for frame in (2_100, 4_000, 6_900, 2_001, 5_555):       # all loaded
        big.follow_time(frame * 0.001)
        big._follow_now()
        qapp.processEvents()
        assert _time_of_current(big) == pytest.approx(frame * 0.001)
    assert not rebuilt
    # Each move wrote the rows it brought on screen, no more.
    assert _written(big) - before < 5 * 60


def test_following_to_another_part_rebuilds_once(big, qapp):
    big.follow_button.setChecked(True)
    big._set_window(0)
    qapp.processEvents()
    rebuilt = []
    render = big._render_window
    big._render_window = lambda: (rebuilt.append(1), render())[1]
    big.follow_time(9.5)
    big._follow_now()
    qapp.processEvents()
    assert len(rebuilt) == 1
    assert _time_of_current(big) == pytest.approx(9.5)
    assert _written(big) < 200
