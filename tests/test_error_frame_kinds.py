# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan
"""
The CAN Trace names the kind of each error frame.

Every reader kept an error frame as a row named "Error frame" and dropped
which error it was, so a log with a stuff error showed no stuff error. The
logs record the kind: BLF and ASC as a controller's error code, MF4 as
``CAN_ErrorFrame.ErrorType``, a PEAK trace as the error's type. The row is now
named after it, "Error frame: stuff error", and carries the node's direction
where the code says it; a frame whose log gives no kind stays "Error frame".

The logs here are written by these tests from the formats' published tables:
no log with a real error frame and its code is at hand.
"""
from __future__ import annotations

import struct

import numpy as np
import pytest

from core import can_errors
from core.can_errors import (
    ACK, ACK_DELIMITER, BIT, CRC, FORM, NO_DIRECTION, OTHER, RX, STUFF, TX, UNKNOWN,
    ErrorKinds,
)
from core.channel_config import ChannelConfig
from core.raw_frame_store import FLAG_ERROR, RawFrameStore

asammdf = pytest.importorskip("asammdf")
can = pytest.importorskip("can")

ENGINE = 0x100
T0 = 1_700_000_000.0


# ── The codes ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize('ecc, kind, direction', [
    (0b10100010, STUFF, RX),       # the line "ErrorFrame ECC: 10100010"
    (0b00000010, BIT, TX),
    (0b01100000, FORM, RX),
    (0b11011111, OTHER, TX),
])
def test_an_sja1000_register_gives_kind_and_direction(ecc, kind, direction):
    assert can_errors.from_sja1000(ecc) == (kind, direction)


@pytest.mark.parametrize('flags, ecc, flags_ext, kind, direction', [
    # "Flags = 0xe CodeExt = 0x20a2 Code = 0x82", a Vector tool's own line.
    (0xE, 0x82, 0x20A2, STUFF, RX),
    # "Not Acknowledge error ... fffe c7 31ca", the same tool's CAN FD line.
    (0xFFFE, 0xC7, 0x31CA, ACK, TX),
    (0x2, 0x00, 0, BIT, RX),
    (0x2, 0x41, 0, FORM, TX),
    (0x2, 0xC3, 0, OTHER, TX),
    (0x2, 0x84, 0, CRC, RX),
    (0x2, 0xC5, 0, ACK_DELIMITER, TX),
    # A core code that names no kind: the extended flags are asked.
    (0x2, 0x3F, (4 << 6) | (3 << 12), CRC, TX),
    (0x2, 0x3F, 0x3F << 6, UNKNOWN, RX),
    # Only an SJA1000 register is valid: 0x82 is then a stuff error, sending.
    (0x1, 0x82, 0x20A2, STUFF, TX),
    # No code is marked valid: nothing is claimed, whatever the bytes say.
    (0x0, 0x82, 0x20A2, UNKNOWN, NO_DIRECTION),
    (0xC, 0x82, 0x20A2, UNKNOWN, NO_DIRECTION),
])
def test_a_vector_error_code_gives_kind_and_direction(flags, ecc, flags_ext, kind,
                                                      direction):
    assert can_errors.from_vector(flags, ecc, flags_ext) == (kind, direction)


def test_the_column_reading_of_vector_codes_is_the_single_one():
    # The bulk BLF reader decodes whole columns: every code, every validity
    # flag and a spread of extended flags must read as one at a time does.
    flags = np.repeat(np.array([0, 1, 2, 3, 0xE, 0xFFFE], dtype=np.uint32), 256 * 6)
    ecc = np.tile(np.repeat(np.arange(256, dtype=np.uint8), 6), 6)
    ext = np.tile(np.array([0, 0x20A2, 0x31CA, (4 << 6) | (3 << 12), 0x3F << 6, 0xFFFF],
                           dtype=np.uint16), 6 * 256)

    kinds, directions = can_errors.vector_kinds(flags, ecc, ext)

    expected = [can_errors.from_vector(int(f), int(e), int(x))
                for f, e, x in zip(flags, ecc, ext)]
    assert list(zip(kinds.tolist(), directions.tolist())) == expected
    assert {kind for kind, _ in expected} == set(range(8)), "a kind is never reached"


def test_mdf_and_peak_types():
    assert can_errors.mdf_kinds(np.array([0, 1, 2, 3, 4, 5, 6, 255], dtype=np.uint8)).tolist() \
        == [UNKNOWN, BIT, FORM, STUFF, CRC, ACK, UNKNOWN, UNKNOWN]
    assert [can_errors.from_peak(code) for code in (1, 2, 4, 8, 0, 3, 16)] \
        == [BIT, FORM, STUFF, OTHER, UNKNOWN, UNKNOWN, UNKNOWN]


@pytest.mark.parametrize('line, kind, direction', [
    ('2.501000 1 ErrorFrame', UNKNOWN, NO_DIRECTION),
    ('2.501010 1 ErrorFrame ECC: 10100010', STUFF, RX),
    ('2.501010 1 ErrorFrame ECC: 01000000', FORM, TX),
    ('2.501010 1 ErrorFrame ECC: 1010x010', UNKNOWN, NO_DIRECTION),
    ('2.501020 2 ErrorFrame Flags = 0xe CodeExt = 0x20a2 Code = 0x82 ID = 0 DLC = 0 '
     'Position = 5 Length = 11300', STUFF, RX),
    ('30.806898 CANFD 5 Tx ErrorFrame Not Acknowledge error, dominant error flag '
     'fffe c7 31ca Arb. 556 44 0 0 f 64 00 00 1331984 11 0 46500250', ACK, TX),
    # The codes are not hex numbers: the words are read.
    ('30.9 CANFD 1 Rx ErrorFrame Stuff error, dominant error flag zz c7 31ca Data 1',
     STUFF, NO_DIRECTION),
    ('31.0 CANFD 1 Rx ErrorFrame CRC error, recessive error flag', CRC, NO_DIRECTION),
])
def test_an_asc_error_line_gives_kind_and_direction(line, kind, direction):
    assert can_errors.from_asc_line(line.encode('ascii').split()) == (kind, direction)


def test_the_names():
    assert can_errors.frame_name(UNKNOWN) == 'Error frame'
    assert [can_errors.frame_name(kind) for kind in range(1, 8)] == [
        'Error frame: bit error', 'Error frame: form error', 'Error frame: stuff error',
        'Error frame: CRC error', 'Error frame: acknowledge error',
        'Error frame: acknowledge delimiter error', 'Error frame: other error',
    ]


# ── Naming the stored rows ────────────────────────────────────────────────

def _store(times, error_rows):
    """A sealed store of frames at *times*; the rows in *error_rows* are
    error frames."""
    count = len(times)
    flags = np.zeros(count, dtype=np.uint8)
    flags[list(error_rows)] = FLAG_ERROR
    store = RawFrameStore()
    store.append_raw_batch(
        np.asarray(times, dtype=np.float64), np.ones(count, dtype=np.uint8),
        np.full(count, ENGINE, dtype=np.uint32), np.zeros(count, dtype=np.uint8),
        np.zeros(count, dtype=np.uint8), flags, bytes(count * 64),
    )
    store.seal()
    return store


def _names(store):
    return [record.frame_name for record in store.get_window(range(len(store)))]


def _kinds(entries, shift=0.0):
    error_kinds = ErrorKinds()
    for time_s, kind in entries:
        error_kinds.add(time_s + shift, kind)
    return error_kinds


def test_rows_are_named_in_the_readers_order():
    store = _store([0.0, 0.1, 0.2, 0.3, 0.4], error_rows=[1, 3, 4])
    try:
        # The reader's times are on another base: only their spacing counts.
        named = store.name_error_frames(
            _kinds([(0.1, STUFF), (0.3, UNKNOWN), (0.4, CRC)], shift=T0))
        assert named == 3
        assert _names(store) == ['', 'Error frame: stuff error', '', 'Error frame',
                                 'Error frame: CRC error']
    finally:
        store.close()


def test_rows_sorted_by_time_are_matched_in_time_order():
    # An MF4 hands over one group after another; the store sorts them. Two
    # frames share a time: they keep the reader's order on both sides.
    store = _store([0.1, 0.2, 0.2, 0.3, 0.4], error_rows=[0, 1, 2, 3, 4])
    try:
        named = store.name_error_frames(
            _kinds([(0.1, BIT), (0.2, FORM), (0.4, ACK), (0.2, STUFF), (0.3, CRC)]))
        assert named == 5
        assert _names(store) == [
            'Error frame: bit error', 'Error frame: form error',
            'Error frame: stuff error', 'Error frame: CRC error',
            'Error frame: acknowledge error']
    finally:
        store.close()


@pytest.mark.parametrize('entries', [
    [(0.1, STUFF)],                               # one entry too few
    [(0.1, STUFF), (0.3, CRC), (0.5, BIT)],       # one too many
    [(0.1, STUFF), (0.35, CRC)],                  # another frame's time
], ids=['too few', 'too many', 'other times'])
def test_entries_that_do_not_fit_the_rows_name_nothing(entries):
    store = _store([0.0, 0.1, 0.2, 0.3], error_rows=[1, 3])
    try:
        assert store.name_error_frames(_kinds(entries)) is None
        assert _names(store) == ['', '', '', '']
    finally:
        store.close()


def test_without_entries_nothing_is_named():
    store = _store([0.0, 0.1], error_rows=[1])
    try:
        assert store.name_error_frames(None) == 0
        assert store.name_error_frames(ErrorKinds()) == 0
        assert _names(store) == ['', '']
    finally:
        store.close()


# ── Each format, through the whole load ───────────────────────────────────

@pytest.fixture()
def load(sample_dbc_path):
    """Run the real Load + Decode worker; close every trace after."""
    from gui.load_worker import LoadWorker

    stores = []

    def run(path, messages=None):
        worker = LoadWorker(str(path), ChannelConfig.from_single_dbc(str(sample_dbc_path)))
        result = {}
        worker.finished.connect(lambda store: result.setdefault("store", store))
        worker.failed.connect(lambda error: result.setdefault("error", error))
        if messages is not None:
            worker.progress.connect(messages.append)
        worker.run()
        assert "error" not in result, result.get("error")
        stores.append(result["store"])
        return result["store"].raw_frame_store

    yield run
    for store in stores:
        if store.raw_frame_store is not None:
            store.raw_frame_store.close()


def _errors(trace):
    """(name, direction) of every error frame of a loaded trace, in its
    order, and the names of the frames that are not error frames."""
    flags = np.frombuffer(trace.flags, dtype=np.uint8)
    records = trace.get_window(range(len(trace)))
    errors = [(record.frame_name, record.direction)
              for record, flag in zip(records, flags) if flag & FLAG_ERROR]
    others = {record.frame_name for record, flag in zip(records, flags)
              if not flag & FLAG_ERROR}
    return errors, others


def _no_error_names(names) -> bool:
    return not any(name.startswith('Error frame') for name in names)


_ASC = '''date Sat Oct 25 10:00:00.000 am 2026
base hex  timestamps absolute
internal events logged
Begin Triggerblock Sat Oct 25 10:00:00.000 am 2026
   0.000000 Start of measurement
   0.010000 1  100             Rx   d 8 10 27 00 00 00 00 00 00
   2.501000 1  ErrorFrame
   2.501010 1  ErrorFrame ECC: 10100010
   2.501020 2  ErrorFrame Flags = 0xe CodeExt = 0x20a2 Code = 0x82 ID = 0 DLC = 0 Position = 5 Length = 11300
   2.501030 1  ErrorFrame ECC: 01000000
   2.600000 1  100             Rx   d 8 11 27 00 00 00 00 00 00
  30.806898 CANFD   2 Tx ErrorFrame Not Acknowledge error, dominant error flag fffe c7 31ca Arb. 556 44 0 0 f 64 00 00 00 00 1331984 11 0 46500250 460a0250 20011736 20010205
  30.900000 1  100             Rx   d 8 12 27 00 00 00 00 00 00
End TriggerBlock
'''


def test_asc_error_lines_are_named(tmp_path, load):
    path = tmp_path / 'errors.asc'
    path.write_text(_ASC.replace('\n', '\r\n'), encoding='ascii')

    errors, others = _errors(load(path))

    assert errors == [
        ('Error frame', 'Unknown'),
        ('Error frame: stuff error', 'Rx'),
        ('Error frame: stuff error', 'Rx'),
        ('Error frame: form error', 'Tx'),
        ('Error frame: acknowledge error', 'Tx'),
    ]
    assert _no_error_names(others)


def _write_error_blf(path):
    """Data frames around one error frame of every object type and code."""
    from can.io import blf

    writer = can.BLFWriter(str(path))

    def data_frame(offset, first_byte):
        writer.on_message_received(can.Message(
            timestamp=T0 + offset, arbitration_id=ENGINE, is_extended_id=False,
            channel=0, data=bytes([first_byte, 0x27, 0, 0, 0, 0, 0, 0])))

    def extended(offset, flags, ecc, flags_ext):
        # channel, length, flags, ecc, position, dlc, frame length, id, flagsExt, data
        writer._add_object(blf.CAN_ERROR_EXT, blf.CAN_ERROR_EXT_STRUCT.pack(
            1, 0, flags, ecc, 5, 0, 11300, 0, flags_ext, bytes(8)), T0 + offset)

    data_frame(0.0, 0x10)
    extended(0.1, 0x2, 0x82, 0)                          # core: stuff, receiving
    extended(0.2, 0x1, 0b01000000, 0)                    # SJA1000: form, sending
    extended(0.3, 0x2, 0x3F, (4 << 6) | (3 << 12))       # extended flags: CRC, sending
    extended(0.4, 0x0, 0x82, 0x20A2)                     # no code valid
    data_frame(0.45, 0x11)
    writer._add_object(2, struct.pack('<HHL', 1, 0, 0), T0 + 0.5)       # CAN_ERROR
    # CAN_FD_ERROR_64: channel, dlc, valid bytes, ecc, flags, errorCodeExt,
    # extFlags, extDataOffset, reserved, id
    writer._add_object(104, struct.pack('<BBBBHHHBBL', 2, 0, 0, 0xC7, 0x2, 0x31CA,
                                        0, 0, 0, 0x55) + bytes(60), T0 + 0.6)
    writer.on_message_received(can.Message(          # as python-can writes one
        timestamp=T0 + 0.7, arbitration_id=0, is_extended_id=False, channel=0,
        is_error_frame=True, data=bytes(8)))
    data_frame(0.8, 0x12)
    writer.stop()
    return path


_BLF_ERRORS = [
    ('Error frame: stuff error', 'Rx'),
    ('Error frame: form error', 'Tx'),
    ('Error frame: CRC error', 'Tx'),
    ('Error frame', 'Unknown'),
    ('Error frame', 'Unknown'),
    ('Error frame: acknowledge error', 'Tx'),
    ('Error frame', 'Unknown'),
]


def test_blf_error_frames_are_named(tmp_path, load):
    errors, others = _errors(load(_write_error_blf(tmp_path / 'errors.blf')))

    assert errors == _BLF_ERRORS
    assert _no_error_names(others)


@pytest.mark.parametrize('per_object', [False, True], ids=['bulk', 'per-object'])
def test_both_blf_readers_give_kind_and_direction(tmp_path, per_object):
    from core.blf_reader import BLFReaderService

    service = BLFReaderService(_write_error_blf(tmp_path / 'errors.blf'))
    batches = (service.iter_raw_batches_per_object() if per_object
               else service.iter_raw_batches())
    times, directions = [], []
    for base, ts, _ch, _ids, _dlcs, dirs, flags, _data in batches:
        for time_s, direction, flag in zip(np.asarray(ts).tolist(), list(dirs),
                                           list(flags)):
            if flag & FLAG_ERROR:
                times.append(base + time_s)
                directions.append(int(direction))

    kinds = service.error_kinds
    assert list(kinds.kinds) == [STUFF, FORM, CRC, UNKNOWN, UNKNOWN, ACK, UNKNOWN]
    assert directions == [RX, TX, TX, NO_DIRECTION, NO_DIRECTION, TX, NO_DIRECTION]
    # One entry per error frame, at that frame's time.
    assert list(kinds.times) == pytest.approx(times, abs=1e-9)


_ERROR_DTYPE = np.dtype([
    ("CAN_ErrorFrame.BusChannel", "u1"),
    ("CAN_ErrorFrame.ID", "<u4"),
    ("CAN_ErrorFrame.Dir", "u1"),
    ("CAN_ErrorFrame.ErrorType", "u1"),
])


def _write_error_mf4(path, mixed=False, error_type=True):
    """Data frames on CAN 1 and two ``CAN_ErrorFrame`` groups whose frames
    interleave in time, so the trace has to be sorted. *mixed* adds a group
    the recorder decoded itself, which sends the file down asammdf's route."""
    from asammdf.blocks import v4_constants as v4c
    from can.io.mf4 import STD_DTYPE
    from tests.test_mdf_trace_order import _bus_group

    mdf = asammdf.MDF(version="4.10")
    records = np.zeros(6, dtype=STD_DTYPE)
    records["CAN_DataFrame.BusChannel"] = 1
    records["CAN_DataFrame.ID"] = ENGINE
    records["CAN_DataFrame.DLC"] = 8
    records["CAN_DataFrame.DataLength"] = 8
    records["CAN_DataFrame.DataBytes"][:, 1] = 0x27
    _bus_group(mdf, records, np.arange(6) * 0.01, "CAN_DataFrame",
               v4c.BUS_TYPE_CAN, "CAN1")
    dtype = _ERROR_DTYPE if error_type else np.dtype(_ERROR_DTYPE.descr[:3])
    for channel, times, types, directions in (
        (1, [0.011, 0.031, 0.051], [3, 1, 4], [0, 1, 0]),
        (2, [0.021, 0.041], [5, 9], [1, 0]),
    ):
        errors = np.zeros(len(times), dtype=dtype)
        errors["CAN_ErrorFrame.BusChannel"] = channel
        errors["CAN_ErrorFrame.Dir"] = directions
        if error_type:
            errors["CAN_ErrorFrame.ErrorType"] = types
        _bus_group(mdf, errors, np.array(times), "CAN_ErrorFrame",
                   v4c.BUS_TYPE_CAN, f"CAN{channel} errors")
    if mixed:
        t = np.arange(50) * 0.001
        mdf.append([asammdf.Signal(np.sin(t), t, name="Speed", unit="km/h")],
                   acq_name="Recorder")
    mdf.save(str(path), overwrite=True)
    mdf.close()
    return path


@pytest.mark.parametrize('mixed', [False, True], ids=['raw frames only', 'mixed'])
def test_mf4_error_frames_are_named_in_time_order(tmp_path, load, mixed):
    messages: list[str] = []

    trace = load(_write_error_mf4(tmp_path / 'errors.mf4', mixed=mixed), messages)
    errors, others = _errors(trace)

    # The two groups arrive one after the other and are sorted into one
    # another; type 9 is none the standard names.
    assert errors == [
        ('Error frame: stuff error', 'Rx'),
        ('Error frame: acknowledge error', 'Tx'),
        ('Error frame: bit error', 'Tx'),
        ('Error frame', 'Rx'),
        ('Error frame: CRC error', 'Rx'),
    ]
    assert _no_error_names(others)
    assert not any('error frames is not shown' in message for message in messages)
    route = any(message.startswith("Bulk decoding") for message in messages)
    assert route is not mixed, "the file took the other route"


def test_an_mf4_without_the_error_type_keeps_the_plain_name(tmp_path, load):
    errors, _ = _errors(load(_write_error_mf4(tmp_path / 'plain.mf4', error_type=False)))

    assert [name for name, _ in errors] == ['Error frame'] * 5


@pytest.mark.parametrize('version, lines', [
    # 1.x: the ID column is the type; data: direction, position, counters.
    ('1.0', ['     1)      1000  0100  2  10 27',
             '     2)      1100  0004  4  ERROR 01 19 0C 21',
             '     3)      1200  0001  4  ERROR 00 19 0C 21',
             '     4)      1300  0010  4  ERROR 01 19 0C 21']),
    ('1.1', ['     1)      1000.0  Rx         0100  2  10 27',
             '     2)      1100.0  Error      0004  4  01 19 0C 21',
             '     3)      1200.0  Error      0001  4  00 19 0C 21',
             '     4)      1300.0  Error      0010  4  01 19 0C 21']),
    # 2.x: data byte 0 is the type.
    ('2.1', ['       1      1000.000 DT 1      0100 Rx -  2    10 27',
             '       2      1100.000 ER 1         - Rx -  5    04 01 02 0C 21',
             '       3      1200.000 ER 1         - Tx -  5    01 00 02 0C 21',
             '       4      1300.000 ER 1         - Rx -  5    10 01 02 0C 21']),
])
def test_peak_error_lines_are_named(tmp_path, load, version, lines):
    from tests.test_trc_reader import _header, _write

    columns = {'2.1': 'N,O,T,B,I,d,R,L,D'}.get(version)
    path = _write(tmp_path / 'errors.trc',
                  lines if version == '1.0' else _header(version, columns) + lines)

    errors, others = _errors(load(path))

    assert errors == [
        ('Error frame: stuff error', 'Rx'),
        ('Error frame: bit error', 'Tx'),
        ('Error frame', 'Rx'),              # type 0x10 is none of PEAK's
    ]
    assert _no_error_names(others)


def test_a_reader_whose_entries_do_not_fit_is_said_in_the_log(tmp_path, load, monkeypatch):
    # Never a wrong kind: with one entry missing no row is named, the load
    # still succeeds and the log says why.
    from core.readers import asc_can_reader

    real = can_errors.ErrorKinds.add
    dropped = []

    def add(self, time_s, kind):
        if not dropped:
            dropped.append(time_s)
            return
        real(self, time_s, kind)

    monkeypatch.setattr(asc_can_reader.ErrorKinds, 'add', add)
    path = tmp_path / 'errors.asc'
    path.write_text(_ASC.replace('\n', '\r\n'), encoding='ascii')
    messages: list[str] = []

    errors, _ = _errors(load(path, messages))

    assert [name for name, _ in errors] == [''] * 5
    assert any('error frames is not shown' in message for message in messages), messages


# ── The window ────────────────────────────────────────────────────────────

def test_the_trace_shows_the_kind_and_finds_it(qapp, tmp_path, load):
    from PySide6.QtCore import Qt
    from gui.raw_frame_dialog import _DIR, _NAME, RawFrameDialog

    path = tmp_path / 'errors.asc'
    path.write_text(_ASC.replace('\n', '\r\n'), encoding='ascii')
    trace = load(path)
    flags = np.frombuffer(trace.flags, dtype=np.uint8)
    dialog = RawFrameDialog(trace)
    try:
        dialog.show()
        qapp.processEvents()
        tree = dialog.tree
        shown = []
        for row in range(tree.topLevelItemCount()):
            item = tree.topLevelItem(row)
            if flags[item.data(0, Qt.ItemDataRole.UserRole)] & FLAG_ERROR:
                shown.append((item.text(_NAME), item.text(_DIR)))
        assert shown == [
            ('Error frame', ''),
            ('Error frame: stuff error', 'Rx'),
            ('Error frame: stuff error', 'Rx'),
            ('Error frame: form error', 'Tx'),
            ('Error frame: acknowledge error', 'Tx'),
        ]
    finally:
        dialog.close()
    # The Trace's search reads the same names.
    assert len(trace.matching_indices('stuff', None)) == 2
    assert len(trace.matching_indices('error frame', None)) == 5


def test_an_error_frame_without_a_name_still_reads_error_frame(qapp):
    # A trace whose error frames were not named (its reader keeps no kinds,
    # or they did not fit the rows) shows them as before, not as blank rows.
    from PySide6.QtCore import Qt
    from gui.raw_frame_dialog import _NAME, RawFrameDialog

    store = _store([0.0, 0.1, 0.2], error_rows=[1])
    flags = np.frombuffer(store.flags, dtype=np.uint8)
    dialog = RawFrameDialog(store)
    try:
        dialog.show()
        qapp.processEvents()
        tree = dialog.tree
        names = [tree.topLevelItem(row).text(_NAME)
                 for row in range(tree.topLevelItemCount())
                 if flags[tree.topLevelItem(row).data(0, Qt.ItemDataRole.UserRole)]
                 & FLAG_ERROR]
        assert names == ['Error frame']
    finally:
        dialog.close()
        store.close()
