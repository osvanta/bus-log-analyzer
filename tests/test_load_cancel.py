# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""A close during a measurement load ends the load, and keeps nothing of it.

The worker threads cannot be stopped from outside, so a closed window used
to hide and let the load run to its end: a 5 GB file kept nine cores busy
for an hour behind a window nobody could see. Now the close sets a flag the
worker and the readers look at between batches of frames, windows of
records and groups to decode; the load stops at the next look, closes the
store it was building and its temporary files, and the window closes.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from core.cancel import CancelToken, LoadCancelled
from tests.fixtures._generate import (
    _can_message_object,
    _diag_request_payload,
    _eng_control_payload,
    _gear_status_payload,
    _write_blf,
)

FIXTURES = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[1]

# The worker reads a BLF in batches of this many frames (gui.load_worker).
BATCH_FRAMES = 65_536
# Well over several batches, so a cancel after the second one leaves most of
# the file unread.
BLF_FRAMES = 6 * BATCH_FRAMES + 1000

_PAYLOADS = (_eng_control_payload(), _gear_status_payload(), _diag_request_payload())


def _frame(index: int):
    """Frame *index* of the fixtures: the three sample.dbc messages in turn."""
    return (
        (index + 1) * 100_000,          # ns
        0x100 + (index % 3) * 0x100,
        _PAYLOADS[index % 3],
    )


@pytest.fixture(scope="module")
def many_batches_blf(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("cancel") / "many_batches.blf"
    _write_blf(path, [
        _can_message_object(ns, 1, arb_id, payload)
        for ns, arb_id, payload in map(_frame, range(BLF_FRAMES))
    ])
    return path


@pytest.fixture(scope="module")
def bus_mf4(tmp_path_factory) -> Path:
    can = pytest.importorskip("can")
    pytest.importorskip("asammdf")
    path = tmp_path_factory.mktemp("cancel") / "bus.mf4"
    with can.MF4Writer(str(path)) as writer:
        for ns, arb_id, payload in map(_frame, range(5000)):
            writer(can.Message(
                timestamp=1_700_000_000 + ns * 1e-9, arbitration_id=arb_id,
                data=payload, is_extended_id=False, channel=0,
            ))
    return path


@pytest.fixture(scope="module")
def mixed_mf4(bus_mf4, tmp_path_factory) -> Path:
    """bus_mf4's frames beside a channel the recorder decoded itself: the
    file asammdf's extraction still decodes. A log of raw frames alone takes
    the BLF route (test_mf4_raw_frame_route.py)."""
    import shutil

    import numpy as np
    asammdf = pytest.importorskip("asammdf")
    path = tmp_path_factory.mktemp("cancel") / "mixed.mf4"
    shutil.copy(bus_mf4, path)
    mdf = asammdf.MDF(str(path))
    t = np.arange(200) * 0.05
    mdf.append([asammdf.Signal(np.sin(t), t, name="Speed", unit="km/h")],
               acq_name="Recorder")
    mdf.save(str(path), overwrite=True)
    mdf.close()
    return path


@pytest.fixture()
def own_temp(tmp_path, monkeypatch) -> Path:
    """Every temporary file of the load lands here, and is counted after."""
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def _worker(measurement, dbc=None):
    pytest.importorskip("PySide6")
    from gui.load_worker import LoadWorker

    worker = LoadWorker(measurement, dbc)
    ended = {"finished": [], "failed": [], "cancelled": []}
    worker.finished.connect(ended["finished"].append)
    worker.failed.connect(ended["failed"].append)
    worker.cancelled.connect(lambda: ended["cancelled"].append(True))
    return worker, ended


def _hold_store(worker, held: list) -> None:
    """Keep the store the worker is building, as a plot started during the
    load would: its files must still be closed when the load is cancelled."""
    store = worker._live_store
    if store is not None and store not in held:
        held.append(store)


def _cancelling_reader(monkeypatch, worker, after_batches: int, held: list):
    """The real reader, cancelling the load as it yields batch *after_batches*."""
    import gui.load_worker as load_worker

    seen = []
    open_reader = load_worker.reader_factory

    def factory(*args):
        reader = open_reader(*args)
        real = reader.iter_raw_batches

        def cancelling(batch_size):
            for batch in real(batch_size):
                _hold_store(worker, held)
                seen.append(len(batch[1]))
                if len(seen) == after_batches:
                    worker.cancel()
                yield batch

        reader.iter_raw_batches = cancelling
        return reader

    monkeypatch.setattr(load_worker, "reader_factory", factory)
    return seen


# ── The worker ───────────────────────────────────────────────────────────

def test_a_cancel_during_the_read_stops_at_the_next_batch(
    many_batches_blf, sample_dbc_path, own_temp, monkeypatch
):
    worker, ended = _worker(many_batches_blf, str(sample_dbc_path))
    held = []
    seen = _cancelling_reader(monkeypatch, worker, after_batches=2, held=held)

    worker.run()

    assert ended == {"finished": [], "failed": [], "cancelled": [True]}
    # Stopped at the first look after the cancel: most of the file unread.
    assert len(seen) == 2
    # The half-built store is closed, though a reference to it is still held
    # here: nothing of it stays in the temp folder.
    assert len(held) == 1
    assert sorted(path.name for path in own_temp.iterdir()) == []


def test_a_cancel_during_the_decode_stops_before_the_next_group(
    many_batches_blf, sample_dbc_path, own_temp, monkeypatch
):
    from core.signal_store import SignalStore

    worker, ended = _worker(many_batches_blf, str(sample_dbc_path))
    held = []
    groups_decoded = []
    real_add = SignalStore.add_series_bulk

    def counting_add(self, *args, **kwargs):
        groups_decoded.append(kwargs.get("message_name"))
        return real_add(self, *args, **kwargs)

    monkeypatch.setattr(SignalStore, "add_series_bulk", counting_add)

    def cancel_once_decoding(message):
        _hold_store(worker, held)
        if message.startswith("Bulk decoding"):
            worker.cancel()

    worker.progress.connect(cancel_once_decoding)
    worker.run()

    assert ended == {"finished": [], "failed": [], "cancelled": [True]}
    # Cancelled as the decode began: not one group was decoded after that.
    assert groups_decoded == []
    assert len(held) == 1
    assert sorted(path.name for path in own_temp.iterdir()) == []


def test_a_load_nobody_cancels_finishes_as_before(
    many_batches_blf, sample_dbc_path, own_temp
):
    worker, ended = _worker(many_batches_blf, str(sample_dbc_path))
    worker.run()
    assert ended["cancelled"] == [] and ended["failed"] == []
    (store,) = ended["finished"]
    try:
        assert store.total_frames == BLF_FRAMES
        assert store.decoded_frames == BLF_FRAMES
    finally:
        store.raw_frame_store.close()
        store.close()


def test_a_cancel_during_a_csv_read_leaves_no_store(wide_csv_path, own_temp, monkeypatch):
    import gui.load_worker as load_worker

    worker, ended = _worker(wide_csv_path)
    held = []
    open_reader = load_worker.reader_factory

    def factory(*args):
        reader = open_reader(*args)
        real = reader.iter_signal_chunks

        def cancelling(*chunk_args):
            for chunk in real(*chunk_args):
                _hold_store(worker, held)
                worker.cancel()
                yield chunk

        reader.iter_signal_chunks = cancelling
        return reader

    monkeypatch.setattr(load_worker, "reader_factory", factory)
    worker.run()
    assert ended == {"finished": [], "failed": [], "cancelled": [True]}
    assert len(held) == 1
    assert sorted(path.name for path in own_temp.iterdir()) == []


def test_a_cancel_during_a_raw_mf4_read_stops_at_the_next_check(
    bus_mf4, sample_dbc_path, own_temp, monkeypatch
):
    """A log of raw frames alone is read in batches as a BLF is; the cancel
    is looked at between them, and the reader's asammdf handle goes with the
    batches when the loader leaves them early."""
    import gui.load_worker as load_worker

    worker, ended = _worker(bus_mf4, str(sample_dbc_path))
    readers = []
    open_reader = load_worker.reader_factory

    def factory(*args):
        reader = open_reader(*args)
        readers.append(reader)
        return reader

    monkeypatch.setattr(load_worker, "reader_factory", factory)

    held = []

    def cancel_once_reading(message):
        _hold_store(worker, held)
        if message.startswith("Reading frames:"):
            worker.cancel()

    worker.progress.connect(cancel_once_reading)
    worker.run()

    assert ended == {"finished": [], "failed": [], "cancelled": [True]}
    assert len(held) == 1
    assert readers[0].decodes_from_raw_frames
    assert readers[0].cancel is worker.cancel_token
    gc.collect()
    assert sorted(path.name for path in own_temp.iterdir()) == []


def test_a_cancel_during_an_mf4_bus_decode_ends_asammdf_and_the_trace(
    mixed_mf4, sample_dbc_path, own_temp, monkeypatch
):
    import gui.load_worker as load_worker

    worker, ended = _worker(mixed_mf4, str(sample_dbc_path))
    readers = []
    open_reader = load_worker.reader_factory

    def factory(*args):
        reader = open_reader(*args)
        readers.append(reader)
        return reader

    monkeypatch.setattr(load_worker, "reader_factory", factory)

    held = []

    def cancel_once_extracting(message):
        _hold_store(worker, held)
        if message.startswith("asammdf bus decode:"):
            worker.cancel()

    worker.progress.connect(cancel_once_extracting)
    worker.run()

    assert ended == {"finished": [], "failed": [], "cancelled": [True]}
    assert len(held) == 1
    # The reader was given the load's flag, so its own passes over the file
    # (the trace read on its thread, the short-frame scan) stop too.
    assert readers[0].cancel is worker.cancel_token
    # asammdf's decoded output is a temporary file it closes when the MDF is
    # let go; the trace store and the recovery copy are closed by name.
    gc.collect()
    assert sorted(path.name for path in own_temp.iterdir()) == []


# ── The reader ───────────────────────────────────────────────────────────

def test_the_mdf_reader_stops_in_its_own_loops(bus_mf4, sample_dbc_path):
    from core.readers.mdf_can_reader import MDFCANReader

    # Cancelled before it starts: the bus-channel scan is the first look.
    reader = MDFCANReader(bus_mf4, str(sample_dbc_path))
    reader.cancel = CancelToken()
    reader.cancel.cancel()
    with pytest.raises(LoadCancelled):
        list(reader.iter_decoded_channel_arrays(None))

    # Cancelled during asammdf's extraction: its progress callback is where
    # the extraction ends, and "except Exception" around it does not turn
    # that into a failed extraction.
    reader = MDFCANReader(bus_mf4, str(sample_dbc_path))
    reader.cancel = CancelToken()
    calls = []

    def progress(current, total):
        calls.append((current, total))
        reader.cancel.cancel()

    with pytest.raises(LoadCancelled):
        list(reader.iter_decoded_channel_arrays(None, progress=progress))
    assert calls, "asammdf never reported progress"
    assert reader.dbc_extraction_failed is False


class _Signal:
    def __init__(self, samples, timestamps):
        self.samples = samples
        self.timestamps = timestamps


def _bus_group(names, cycles, bus_type=None):
    """A group as the reader sees it: a CAN bus-logging channel group."""
    from types import SimpleNamespace
    from asammdf.blocks import v4_constants as v4c

    return SimpleNamespace(
        channel_group=SimpleNamespace(
            flags=v4c.FLAG_CG_BUS_EVENT, cycles_nr=cycles,
            acq_source=SimpleNamespace(
                bus_type=v4c.BUS_TYPE_CAN if bus_type is None else bus_type
            ),
        ),
        channels=[SimpleNamespace(name=name, channel_type=0) for name in names],
    )


_CAN_NAMES = [
    "time", "CAN_DataFrame", "CAN_DataFrame.BusChannel", "CAN_DataFrame.ID",
    "CAN_DataFrame.IDE", "CAN_DataFrame.DataLength", "CAN_DataFrame.DataBytes",
]


def test_the_bus_channel_scan_stops_at_the_next_window(monkeypatch):
    """One window of records is read after the cancel, not the other two."""
    import numpy as np
    from core.readers import mdf_can_reader

    monkeypatch.setattr(mdf_can_reader, "_TRACE_CHUNK_RECORDS", 10)
    token = CancelToken()
    reads = []

    class _MDF:
        groups = [_bus_group(_CAN_NAMES, cycles=30)]

        def get(self, name, **kwargs):
            reads.append(kwargs["record_offset"])
            token.cancel()
            return (np.ones(kwargs["record_count"], dtype=np.uint8),)

    with pytest.raises(LoadCancelled):
        mdf_can_reader._bus_channels(_MDF(), token)
    assert reads == [0]
    # Nobody cancels: every window is read, the channel is found.
    assert mdf_can_reader._bus_channels(_MDF(), CancelToken()) == {"CAN": [1], "LIN": []}


def test_the_short_frame_scan_stops_at_the_next_window(monkeypatch):
    import numpy as np
    from core.readers import mdf_can_reader
    from core.readers.mdf_can_reader import MDFCANReader

    monkeypatch.setattr(mdf_can_reader, "_TRACE_CHUNK_RECORDS", 10)
    token = CancelToken()
    selects = []

    class _Source:
        groups = [_bus_group(_CAN_NAMES, cycles=30)]

        def select(self, specs, record_offset, record_count):
            selects.append(record_offset)
            token.cancel()
            count = record_count
            return [
                _Signal(np.full(count, 0x100, dtype=np.uint32), np.arange(count, dtype=float)),
                _Signal(np.full(count, 8, dtype=np.uint8), None),
                _Signal(np.ones(count, dtype=np.uint8), None),
                _Signal(np.zeros(count, dtype=np.uint8), None),
            ]

    messages = {("id", 1, 0x100, False): ("EngineControl", 8, 8)}
    with pytest.raises(LoadCancelled):
        MDFCANReader._short_raw_frames(_Source(), messages, token)
    assert selects == [0]
    # Nobody cancels: three windows, no frame shorter than its message.
    selects.clear()
    assert MDFCANReader._short_raw_frames(_Source(), messages, CancelToken()) == {}
    assert selects == [0, 10, 20]


def test_the_trace_read_stops_at_the_next_window(monkeypatch, tmp_path):
    """The CAN Trace is read on a thread of its own, from the reader's loop."""
    import numpy as np
    from types import SimpleNamespace
    from core.readers import mdf_can_reader
    from core.readers.mdf_can_reader import MDFCANReader

    monkeypatch.setattr(mdf_can_reader, "_TRACE_CHUNK_RECORDS", 10)
    record = np.dtype([
        ("CAN_DataFrame.BusChannel", np.uint8), ("CAN_DataFrame.ID", np.uint32),
        ("CAN_DataFrame.DataLength", np.uint8), ("CAN_DataFrame.DataBytes", np.uint8, (8,)),
    ])
    gets = []

    class _MDF:
        def __init__(self, *args, **kwargs):
            self.groups = [_bus_group(_CAN_NAMES, cycles=30)]

        def get(self, group, index, raw, record_offset, record_count):
            gets.append(record_offset)
            samples = np.zeros(record_count, dtype=record)
            samples["CAN_DataFrame.ID"] = 0x100
            samples["CAN_DataFrame.DataLength"] = 8
            return _Signal(samples, np.arange(record_count, dtype=float))

        def close(self):
            pass

    reader = MDFCANReader(tmp_path / "bus.mf4", str(FIXTURES / "sample.dbc"))
    reader.cancel = CancelToken()
    batches = []

    def on_batch(timestamps, *columns):
        batches.append(len(timestamps))
        reader.cancel.cancel()

    with pytest.raises(LoadCancelled):
        reader._load_raw_frame_arrays(SimpleNamespace(MDF=_MDF), on_batch)
    assert batches == [10]
    assert gets == [0, 10]     # the second window was read, not handed on

    # Nobody cancels: all three windows reach the trace.
    reader.cancel = CancelToken()
    gets.clear()
    frames = reader._load_raw_frame_arrays(
        SimpleNamespace(MDF=_MDF), lambda timestamps, *columns: None
    )
    assert frames == 30 and gets == [0, 10, 20]


def test_asammdf_extraction_ends_at_the_progress_call_after_the_cancel(monkeypatch, tmp_path):
    """A cancel during extract_bus_logging is raised from its progress
    callback, and the reader's "except Exception" fallbacks let it through."""
    import sys
    from types import SimpleNamespace
    from core.readers.mdf_can_reader import MDFCANReader

    progress_calls = []

    class _MDF:
        groups: list = []

        def __init__(self, *args, **kwargs):
            pass

        def configure(self, **kwargs):
            pass

        def extract_bus_logging(self, database_files, ignore_value2text_conversion, progress):
            for current in range(4):
                progress(current, 3)
                progress_calls.append(current)
            raise AssertionError("the extraction ran to its end")

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "asammdf", SimpleNamespace(MDF=_MDF))
    reader = MDFCANReader(tmp_path / "bus.mf4", str(FIXTURES / "sample.dbc"))
    reader.cancel = CancelToken()
    seen = []

    def progress(current, total):
        seen.append(current)
        reader.cancel.cancel()

    with pytest.raises(LoadCancelled):
        list(reader.iter_decoded_channel_arrays(None, progress=progress))
    assert seen == [0]
    assert progress_calls == [0]
    assert reader.dbc_extraction_failed is False


def test_chunked_grouping_stops_at_the_next_chunk():
    import numpy as np
    from gui.load_worker import _group_frames_chunked

    flags = np.zeros(100, dtype=np.uint8)
    channels = np.ones(100, dtype=np.uint8)
    arb_ids = np.arange(100, dtype=np.uint32) % 7
    token = CancelToken()
    token.cancel()
    with pytest.raises(LoadCancelled):
        _group_frames_chunked(flags, channels, arb_ids, chunk_rows=10, cancel=token)
    sort_idx, boundaries = _group_frames_chunked(
        flags, channels, arb_ids, chunk_rows=10, cancel=CancelToken()
    )
    assert len(sort_idx) == 100 and len(boundaries) == 8


def test_the_shared_default_token_cannot_be_cancelled():
    from core.cancel import NOT_CANCELLED

    NOT_CANCELLED.check()
    with pytest.raises(TypeError):
        NOT_CANCELLED.cancel()


# ── The window ───────────────────────────────────────────────────────────

def test_a_result_reaching_a_closing_window_is_closed_not_shown(qapp, own_temp):
    """The load finished just before the close's cancel reached it."""
    from core.raw_frame_store import RawFrameStore
    from core.signal_store import SignalStore
    from gui.main_window import MainWindow

    store = SignalStore()
    store.raw_frame_store = RawFrameStore()
    store.raw_frame_store.append(
        timestamp=0.0, channel=1, arb_id=0x100, dlc=8, direction=0,
        is_extended=False, is_fd=False, data=bytes(8), frame_name="", decoded=False,
    )
    # The files are asked themselves as well as the folder: only Windows keeps
    # the name of an open temporary file, so elsewhere the folder is empty from
    # the start and cannot tell a closed store from an open one.
    payload = store.raw_frame_store._payload
    files = [payload.short_file, payload.long_file]
    assert not any(file.closed for file in files)
    if sys.platform == "win32":
        assert list(own_temp.iterdir()), "the store's files are where they are counted"

    window = MainWindow("Osvanta Bus Log Analyzer", "test")
    window._closing = True
    window._on_worker_finished(store)

    assert window.store is None
    assert all(file.closed for file in files)
    assert sorted(path.name for path in own_temp.iterdir()) == []


# A whole application, as tests/test_closing_while_busy.py runs one: a
# thread destroyed while it runs ends the process without a word, so the exit
# code is the check. The reader hands over one batch every HOLD_S seconds, so
# the load uncancelled would take batches × HOLD_S; closed after the first
# batch, it must be over within a couple of them.
HOLD_S = 0.5

_CLOSE_DURING_LOAD = r"""
import json, os, sys, tempfile, threading, time
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

measurement, dbc, hold_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
app = QApplication(sys.argv[:1])
import gui.load_worker as load_worker
import gui.main_window as main_window
from gui import app_log, session_restore
from core.channel_config import ChannelConfig

log = app_log.AppLog("Osvanta Bus Log Analyzer", "00.00.99")
dialogs = []

def record_dialog(*args, **kwargs):
    dialogs.append(str(args[1]))
    return QMessageBox.StandardButton.Ok

for name in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, name, staticmethod(record_dialog))

first_batch = threading.Event()
batches = []
open_reader = load_worker.reader_factory

def slow_reader_factory(*args):
    reader = open_reader(*args)
    real = reader.iter_raw_batches
    def slow(batch_size):
        for batch in real(batch_size):
            batches.append(len(batch[1]))
            first_batch.set()
            time.sleep(hold_s)
            yield batch
    reader.iter_raw_batches = slow
    return reader

load_worker.reader_factory = slow_reader_factory

window = main_window.MainWindow("Osvanta Bus Log Analyzer", "00.00.99")
window.show()
window.measurement_path = window.blf_path = measurement
window.channel_config = ChannelConfig.from_single_dbc(dbc)
closed_at = []

def start():
    window.load_data()
    close_when_loading()

def close_when_loading():
    if not first_batch.is_set():
        QTimer.singleShot(10, close_when_loading)
        return
    window.close()
    closed_at.append(time.monotonic())
    visible = [w.windowTitle() for w in app.topLevelWidgets() if w.isVisible()]
    print(json.dumps({"visible_after_close": visible}), flush=True)

QTimer.singleShot(0, start)
code = app.exec()
ended_at = time.monotonic()
log.close()
data_dir = Path(os.environ["OSVANTA_DATA_DIR"])
print(json.dumps({
    "exit": code,
    "result_applied": window.store is not None,
    "dialogs": dialogs,
    "seconds_after_close": ended_at - closed_at[0],
    "batches": len(batches),
    "temp_left": sorted(p.name for p in Path(tempfile.gettempdir()).iterdir()),
    "session_files": sorted(p.name for p in data_dir.rglob("*") if p.is_file()),
    "log": Path(os.environ["OSVANTA_APP_LOG"]).read_text(encoding="utf-8"),
}), flush=True)
sys.exit(code)
"""


def test_closing_the_window_ends_the_load_and_keeps_nothing_of_it(
    many_batches_blf, sample_dbc_path, tmp_path
):
    pytest.importorskip("PySide6")
    temp = tmp_path / "temp"
    data = tmp_path / "data"
    temp.mkdir()
    data.mkdir()
    completed = subprocess.run(
        [sys.executable, "-c", _CLOSE_DURING_LOAD,
         str(many_batches_blf), str(sample_dbc_path), str(HOLD_S)],
        cwd=REPO_ROOT,
        env=dict(
            os.environ,
            QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(REPO_ROOT),
            TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp),
            OSVANTA_DATA_DIR=str(data),
            OSVANTA_APP_LOG=str(tmp_path / "app.log"),
            # The last session is kept here, not beside the source tree: a
            # cancelled load must not be what it keeps.
            OSVANTA_SESSION_RESTORE="1",
        ),
        capture_output=True, text=True, timeout=120,
    )

    assert completed.returncode == 0, completed.stderr[-4000:]
    closed, ended = (
        json.loads(line) for line in completed.stdout.splitlines()
        if line.startswith("{")
    )
    assert closed == {"visible_after_close": []}
    # Over within a couple of batches, not after all of them.
    assert ended["batches"] < BLF_FRAMES // BATCH_FRAMES
    assert ended["seconds_after_close"] < 2.5 * HOLD_S
    # Nothing half-finished is shown, saved or left behind.
    assert ended["result_applied"] is False
    assert ended["dialogs"] == []
    assert ended["temp_left"] == []
    assert ended["session_files"] == []
    # One line in the app log says why the load ended.
    cancelled_lines = [
        line for line in ended["log"].splitlines() if "Decode cancelled" in line
    ]
    assert len(cancelled_lines) == 1, ended["log"]
    assert "window was closed" in cancelled_lines[0]
    assert "Decode finished" not in ended["log"]
    assert "ERROR" not in ended["log"]
