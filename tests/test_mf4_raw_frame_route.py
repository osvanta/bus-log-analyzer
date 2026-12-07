# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan
"""
An MF4 of raw frames alone is decoded as a BLF is, and pre-scanned as one.

asammdf's extraction read a bus-logging MF4 once per database, once more for
the frame lengths and once for the CAN Trace, in asammdf's per-fragment
Python: a 5.4 GB log took over fifteen minutes where the same frames in a BLF
took three. The pre-scan, through python-can's MF4Reader, let asammdf build
its bus-logging map on open, which reads every frame of the file -- half a
minute before the first of the 50,000 frames the scan looks at.

A mixed file, whose recorder-decoded channels asammdf reads lazily beside the
frames, keeps asammdf's extraction.
"""
from __future__ import annotations

import numpy as np
import pytest

import core.readers as readers
from core.bus_types import BusType
from core.channel_config import ChannelConfig
from core.readers import prescan_measurement
from core.readers.mdf_can_reader import MDFCANReader, _frame_batches
from tests.test_mdf_trace_order import (
    CAN1, CAN2, PERIOD, START, _assert_same_signals, _bus_group, _can_rows,
    _times, _trace, _write_blf, _write_mf4, _write_mixed_mf4,
)

asammdf = pytest.importorskip("asammdf")
can = pytest.importorskip("can")

ERROR_DTYPE = np.dtype([
    ("CAN_ErrorFrame.BusChannel", "u1"),
    ("CAN_ErrorFrame.ID", "<u4"),
    ("CAN_ErrorFrame.ErrorType", "u1"),
])


def _mf4_with_ids(path, ids_by_channel, error_frames=0):
    """One ``CAN_DataFrame`` group per channel, one frame per ID in order,
    and optionally a ``CAN_ErrorFrame`` group on CAN 1 beside them."""
    from asammdf.blocks import v4_constants as v4c
    from can.io.mf4 import STD_DTYPE

    mdf = asammdf.MDF(version="4.10")
    for channel, ids in ids_by_channel.items():
        ids = list(ids)
        records = np.zeros(len(ids), dtype=STD_DTYPE)
        records["CAN_DataFrame.BusChannel"] = channel
        records["CAN_DataFrame.ID"] = ids
        records["CAN_DataFrame.DLC"] = 8
        records["CAN_DataFrame.DataLength"] = 8
        _bus_group(mdf, records, np.arange(len(ids)) * PERIOD,
                   "CAN_DataFrame", v4c.BUS_TYPE_CAN, f"CAN{channel}")
    if error_frames:
        records = np.zeros(error_frames, dtype=ERROR_DTYPE)
        records["CAN_ErrorFrame.BusChannel"] = 1
        _bus_group(mdf, records, np.arange(error_frames) * PERIOD + PERIOD / 3,
                   "CAN_ErrorFrame", v4c.BUS_TYPE_CAN, "CAN1 errors")
    mdf.save(str(path), overwrite=True)
    mdf.close()
    return path


@pytest.fixture()
def load(sample_dbc_path):
    """Run the real Load + Decode worker synchronously; close every trace after."""
    from gui.load_worker import LoadWorker

    stores = []

    def run(path, messages=None):
        config = ChannelConfig(channels={CAN1: str(sample_dbc_path),
                                         CAN2: str(sample_dbc_path)})
        worker = LoadWorker(str(path), config)
        result = {}
        worker.finished.connect(lambda store: result.setdefault("store", store))
        worker.failed.connect(lambda error: result.setdefault("error", error))
        if messages is not None:
            worker.progress.connect(messages.append)
        worker.run()
        assert "error" not in result, result.get("error")
        stores.append(result["store"])
        return result["store"]

    yield run
    for store in stores:
        if store.raw_frame_store is not None:
            store.raw_frame_store.close()


# ── the pre-scan ─────────────────────────────────────────────────────────

def test_the_prescan_leaves_the_bus_logging_map_unbuilt(tmp_path, monkeypatch):
    path = _write_mf4(tmp_path / "two.mf4", _can_rows(50))
    opens = []
    real = asammdf.MDF

    def spy(*args, **kwargs):
        opens.append(kwargs.get("process_bus_logging", True))
        return real(*args, **kwargs)

    monkeypatch.setattr(asammdf, "MDF", spy)
    monkeypatch.setattr(
        can, "MF4Reader",
        lambda *a, **k: pytest.fail("python-can's MF4Reader lets asammdf build the map"),
    )

    scan = prescan_measurement(str(path))

    assert scan.channels == [CAN1, CAN2]
    assert opens and not any(opens), "an open built the bus-logging map"


def test_the_prescan_finds_what_python_can_found(tmp_path):
    ids = {1: [0x100, 0x1F0, 0x100, 0x7FF], 2: [0x1ABCDE00 | 0x80000000, 0x200]}
    path = _mf4_with_ids(tmp_path / "ids.mf4", ids)

    scan = prescan_measurement(str(path))

    # python-can's reader, the pre-scan's former source, is the oracle.
    expected: dict = {}
    with can.MF4Reader(str(path)) as reader:
        for message in reader:
            expected.setdefault((BusType.CAN, int(message.channel)), set()).add(
                message.arbitration_id)
    assert dict(scan.ids_per_channel) == expected
    assert scan.ids_per_channel[CAN2] == {0x1ABCDE00, 0x200}   # the IDE bit masked off
    assert scan.channels == [CAN1, CAN2]


def test_the_prescan_reads_a_bounded_window(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "_PRESCAN_LIMIT", 10)
    path = _mf4_with_ids(tmp_path / "ids.mf4", {1: range(0x100, 0x128)})

    scan = prescan_measurement(str(path))

    assert scan.ids_per_channel[CAN1] == set(range(0x100, 0x10A)), \
        "more records than the limit were read"


def test_error_frames_add_no_frame_id(tmp_path):
    # python-can gave an error frame arbitration ID 0, so every log with
    # error frames offered a message 0 to the Database Manager.
    path = _mf4_with_ids(tmp_path / "err.mf4", {1: [0x100, 0x101]}, error_frames=3)

    scan = prescan_measurement(str(path))

    assert scan.ids_per_channel == {CAN1: {0x100, 0x101}}


# ── the route ────────────────────────────────────────────────────────────

def test_a_raw_only_mf4_is_decoded_as_a_blf_is(tmp_path, load, monkeypatch):
    monkeypatch.setattr(
        asammdf.MDF, "extract_bus_logging",
        lambda self, *a, **k: pytest.fail("asammdf's extraction ran"),
    )
    rows = _can_rows(400)
    messages: list[str] = []

    mf4 = load(_write_mf4(tmp_path / "two.mf4", rows), messages)
    blf = load(_write_blf(tmp_path / "two.blf", rows))

    assert mf4.sample_cache is None, "signals left in asammdf's decoded file"
    assert any(m.startswith("Bulk decoding") for m in messages), messages
    _assert_same_signals(mf4, blf)
    assert _trace(mf4) == _trace(blf)
    assert np.all(np.diff(_times(mf4)) > 0), "the trace is not in time order"


def test_the_reader_says_which_route_a_file_takes(tmp_path, sample_dbc_path):
    raw_only = _write_mf4(tmp_path / "raw.mf4", _can_rows(5))
    mixed = _write_mixed_mf4(tmp_path / "mixed.mf4", _can_rows(5))

    assert MDFCANReader(raw_only, sample_dbc_path).decodes_from_raw_frames
    assert not MDFCANReader(mixed, sample_dbc_path).decodes_from_raw_frames


def test_a_mixed_mf4_keeps_asammdf_extraction(tmp_path, load):
    path = _write_mixed_mf4(tmp_path / "mixed.mf4", _can_rows(50))

    store = load(path)

    keys = {str(key) for key in store._series_by_key}
    assert any("Recorder" in key and "Speed" in key for key in keys), keys
    assert any("EngSpeed" in key for key in keys), keys
    assert store.sample_cache is not None, "the decoded signals are not asammdf's"


def test_a_group_that_cannot_be_read_is_reported_and_the_rest_decoded(
        tmp_path, load, monkeypatch):
    import core.readers.mdf_can_reader as module
    path = _write_mf4(tmp_path / "two.mf4", _can_rows(100))
    real = module._record_chunks

    def broken(source, group_idx, index, group):
        if group_idx == 1:                      # CAN 2's group
            raise OSError("block unreadable")
        yield from real(source, group_idx, index, group)

    monkeypatch.setattr(module, "_record_chunks", broken)

    store = load(path)

    assert {row[1] for row in _trace(store)} == {1}
    assert len(_trace(store)) == 100
    assert any("CAN_DataFrame" in warning for warning in store.load_warnings),         store.load_warnings


def test_the_time_base_is_the_earliest_group_start(tmp_path, load):
    # CAN 1's group comes first in the file but starts a second after CAN 2's.
    rows = [(START + 1.0 + i * PERIOD, 1, bytes(8)) for i in range(20)]
    rows += [(START + i * PERIOD, 2, bytes(8)) for i in range(20)]

    store = load(_write_mf4(tmp_path / "late_first.mf4", rows))

    times = _times(store)
    assert times.min() == 0.0
    assert np.all(times >= 0), "a group before the first one went negative"
    assert len(times) == 40


def test_frame_batches_follow_the_blf_layout():
    timestamps = 10.0 + np.arange(7) * 0.5
    rows = np.arange(7 * 8, dtype=np.uint8).reshape(7, 8)
    columns = (np.ones(7), np.full(7, 0x123), np.full(7, 8), np.full(7, 2),
               np.zeros(7), rows)

    batches = list(_frame_batches(10.0, 3, timestamps, *columns))

    assert [len(batch[1]) for batch in batches] == [3, 3, 1]
    base_ts, times, channels, ids, dlcs, dirs, flags, block = batches[0]
    assert base_ts == 10.0 and times.tolist() == [0.0, 0.5, 1.0]
    assert (channels.dtype, ids.dtype, dlcs.dtype, dirs.dtype, flags.dtype) == \
        (np.uint8, np.uint32, np.uint8, np.uint8, np.uint8)
    assert block.shape == (3 * 64,)
    assert block[:8].tolist() == list(range(8)) and not block[8:64].any()
    assert block[64:72].tolist() == list(range(8, 16))
    assert batches[2][7].shape == (64,)
