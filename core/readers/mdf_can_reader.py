# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
MDFCANReader — reads ASAM MDF4 bus logging files (.mf4 / .mdf) that store
raw CAN frames using the ``CAN_DataFrame.*`` channel group structure.

python-can's ``MF4Reader`` wraps asammdf internally and yields
``can.Message`` objects — the exact same interface as ``BLFReader`` and
``ASCReader``.  This means the entire existing DBC decode pipeline
(DBCDecoder, LoadWorker, RawFrameStore, DBC Manager) works without any
changes.

Requires both ``asammdf>=7.0`` and the MF4 support in ``python-can>=4.6``.

Usage in ``reader_factory``::

    if MDFReader.is_bus_logging(path):          # fast probe, < 50 ms
        return MDFCANReader(path, DBCDecoder(dbc_path))
    else:
        return MDFReader(path)                   # pre-decoded path

``BusChannel`` field maps to CAN channel numbers directly — 1-indexed
as stored in the MDF file (Vector / ASAM convention is 1-based).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import itertools
from pathlib import Path
from typing import Iterator
import re

import can
import numpy as np

from core.bus_types import BusType
from core.cancel import NOT_CANCELLED, CancelToken
from core.models import RawFrame, DecodedSignalSample
from core.dbc_decoder import (
    DBCDecoder,
    multi_sender_messages,
    source_address_message_name,
)
from core.can_errors import ErrorKinds, mdf_kinds
from core.raw_frame_store import FLAG_BRS, FLAG_ERROR, FLAG_LIN, FLAG_REMOTE
from core.readers.mdf_reader import MDFReader, MDFSampleSource, _channel_failure_text
from core.readers.mdf_recovery import (
    make_bounded_mdf4_copy,
    remove_recovery_copy,
)


class MDFCANReadError(RuntimeError):
    pass


# The ASAM MDF bus-logging groups of CAN frames, and the flag each sets.
_CAN_FRAME_ROOTS = {
    "CAN_DataFrame": 0,
    "CAN_ErrorFrame": FLAG_ERROR,
    "CAN_RemoteFrame": FLAG_REMOTE,
}

#: Every bus event structure the raw-frame route reads.
_FRAME_ROOTS = frozenset(_CAN_FRAME_ROOTS) | {"LIN_Frame"}

#: Raw frame records read per get(): a CAN FD record is up to about 80 bytes.
_TRACE_CHUNK_RECORDS = 1 << 20
#: A raw frame store row holds this many payload bytes.
_ROW_BYTES = 64


def _frame_batches(
    base_ts, batch_size, timestamps, channels, arb_ids, dlcs, directions,
    flags, data_rows,
):
    """Yield one chunk of frame columns as BLF-layout batches.

    Time stamps relative to *base_ts*, the payload widened to a 64-byte row
    and flattened, every column a NumPy array; see BLFReaderService.
    """
    count = len(timestamps)
    if count == 0:
        return
    rows = np.asarray(data_rows, dtype=np.uint8)
    if rows.ndim == 1:
        rows = rows.reshape(count, -1)
    width = min(int(rows.shape[1]), _ROW_BYTES)
    block = np.zeros((count, _ROW_BYTES), dtype=np.uint8)
    block[:, :width] = rows[:, :width]
    columns = (
        np.asarray(timestamps, dtype=np.float64) - base_ts,
        np.asarray(channels, dtype=np.uint8),
        np.asarray(arb_ids, dtype=np.uint32),
        np.asarray(dlcs, dtype=np.uint8),
        np.asarray(directions, dtype=np.uint8),
        np.asarray(flags, dtype=np.uint8),
    )
    for start in range(0, count, batch_size):
        end = min(count, start + batch_size)
        yield (
            base_ts, *(column[start:end] for column in columns),
            block[start:end].reshape(-1),
        )


#: asammdf's read fragment for DBC extraction; see _bus_decode().
_EXTRACT_FRAGMENT_BYTES = 64 << 20


def _record_chunks(source, group_idx, index, group):
    """Yield the raw records of *group* as Signals, a chunk at a time."""
    cycles = int(
        getattr(getattr(group, "channel_group", None), "cycles_nr", 0) or 0
    )
    if cycles <= 0:
        yield source.get(group=group_idx, index=index, raw=True)
        return
    for offset in range(0, cycles, _TRACE_CHUNK_RECORDS):
        yield source.get(
            group=group_idx,
            index=index,
            raw=True,
            record_offset=offset,
            record_count=min(_TRACE_CHUNK_RECORDS, cycles - offset),
        )


def _bus_channels(mdf, cancel: CancelToken = NOT_CANCELLED) -> dict[str, list[int]]:
    """
    The CAN and LIN bus channels in a bus log, read a chunk at a time.
    *cancel* is looked at before each chunk.

    asammdf builds a bus-logging map while opening a file unless told not to
    (``process_bus_logging=False``), from per-frame arrays of each whole
    bus-logging group: for a long log, memory in proportion to it. Its CAN
    keys are the bus channels, but its LIN keys are frame IDs, so the
    channels are read from the frames here. A LIN group without
    ``BusChannel`` is on channel 1, as asammdf takes it.
    """
    from asammdf.blocks import v4_constants as v4c

    channels: dict[str, set[int]] = {"CAN": set(), "LIN": set()}
    for group_idx, group in enumerate(getattr(mdf, "groups", ())):
        channel_group = getattr(group, "channel_group", None)
        if channel_group is None or not channel_group.flags & v4c.FLAG_CG_BUS_EVENT:
            continue
        source = getattr(channel_group, "acq_source", None)
        if not source:
            continue
        names = [getattr(channel, "name", "") for channel in group.channels]
        cycles = int(getattr(channel_group, "cycles_nr", 0) or 0)
        reads = []
        if (
            source.bus_type in (v4c.BUS_TYPE_CAN, v4c.BUS_TYPE_OTHER)
            and "CAN_DataFrame" in names
        ):
            reads.append(("CAN", "CAN_DataFrame.BusChannel"))
        if (
            source.bus_type in (v4c.BUS_TYPE_LIN, v4c.BUS_TYPE_OTHER)
            and "LIN_Frame" in names
        ):
            if "LIN_Frame.BusChannel" in names:
                reads.append(("LIN", "LIN_Frame.BusChannel"))
            elif cycles:
                channels["LIN"].add(1)
        for bus, channel_name in reads:
            for offset in range(0, cycles, _TRACE_CHUNK_RECORDS):
                cancel.check()
                values = mdf.get(
                    channel_name,
                    group=group_idx,
                    record_offset=offset,
                    record_count=min(_TRACE_CHUNK_RECORDS, cycles - offset),
                    samples_only=True,
                )[0]
                channels[bus].update(int(value) for value in np.unique(values))
    return {bus: sorted(found) for bus, found in channels.items()}


#: SampleCache numbers a DBC-decoded group g as DBC_GROUP_BASE + g, apart from
#: the recorder-decoded groups of the same file.
DBC_GROUP_BASE = 1 << 20


def _bytes_needed(signal) -> int:
    """How many bytes a frame must hold for *signal*, a cantools signal, to be
    in it, as cantools decides with ``allow_truncated``."""
    if signal.byte_order == "little_endian":
        last_bit = signal.start + signal.length - 1
    else:
        # Motorola: the start bit is the most significant one, counted from
        # bit 7 of byte 0 down; the signal runs on in transmission order.
        last_bit = 8 * (signal.start // 8) + (7 - signal.start % 8) + signal.length - 1
    return last_bit // 8 + 1


def _j1939_pgn_and_sa(frame_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The PGN and source address of 29-bit frame IDs, as asammdf reads them."""
    tmp = frame_ids >> 8
    pf = (frame_ids >> 16) & 0xFF
    pgn = np.where(pf >= 240, (tmp & 0x3FF00) + (tmp & 0xFF), tmp & 0x3FF00)
    return pgn, frame_ids & 0xFF


class _ShortFrames:
    """
    The samples asammdf decoded from frames too short to hold them.

    asammdf reads each frame's ``DataBytes`` at its message's full length and
    never its ``DataLength``, so a signal past the end of a short frame comes
    back as whatever pads the record. The other formats leave such a signal
    out of that frame, as cantools and the CAN Trace do. For each decoded
    group with short frames this keeps the length of the frame behind each
    sample and the bytes each signal needs, so the same samples are left out
    wherever the group is read. asammdf also fills a LIN bus's group with the
    frames of its ID from every bus; another bus's frame counts as holding
    nothing, so all of its samples are left out.
    """

    def __init__(self) -> None:
        self._groups: dict[int, tuple[np.ndarray, dict[str, int]]] = {}
        self.frames = 0                  # shorter than the message they matched
        self.messages: set[str] = set()

    def add(self, group: int, lengths: np.ndarray, needed: dict[str, int]) -> None:
        self._groups[group] = (lengths, needed)

    def has(self, group: int) -> bool:
        return group in self._groups

    def keep(self, group: int, signal_name: str, count: int) -> np.ndarray | None:
        """Which of the *count* samples of *signal_name* in *group* came from
        frames that hold it; None when all did, or when *count* is not the
        group's (nothing is left out on a guess)."""
        entry = self._groups.get(group)
        if entry is None:
            return None
        lengths, needed = entry
        need = needed.get(signal_name)
        if need is None or len(lengths) != count:
            return None
        keep = lengths >= need
        return None if keep.all() else keep

    def count(self, group: int, signal_name: str, cycles: int) -> int:
        """How many of the group's *cycles* samples *signal_name* keeps."""
        keep = self.keep(group, signal_name, cycles)
        return cycles if keep is None else int(keep.sum())

    def apply(self, group: int, signal_name: str, timestamps, values, display):
        """*timestamps*, *values* and *display* values without the samples
        from frames too short for *signal_name*."""
        keep = self.keep(group, signal_name, len(timestamps))
        if keep is None:
            return timestamps, values, display
        if display is not None and len(display):
            display = (
                np.asarray(display)[keep] if isinstance(display, np.ndarray)
                else [display[i] for i in np.flatnonzero(keep).tolist()]
            )
        return np.asarray(timestamps)[keep], np.asarray(values)[keep], display


class _BusDecodeHandles:
    """What a bus decode hands over: its open decoded MDFs and signal names."""

    def __init__(self, native_source, extracted, recovery_path,
                 j1939_groups, metadata_by_key, short_frames=None) -> None:
        self.native_source = native_source
        self.extracted = extracted
        self.recovery_path = recovery_path
        self.j1939_groups = j1939_groups
        self.metadata_by_key = metadata_by_key
        self.short_frames = short_frames or _ShortFrames()

    def close(self) -> None:
        for mdf in (self.extracted, self.native_source):
            if mdf is not None:
                try:
                    mdf.close()
                except Exception:
                    pass
        remove_recovery_copy(self.recovery_path)


class BusDecodeSources:
    """
    A decoded bus log, left in its files.

    ``signals`` lists ``(group, channel, message_name, message_id,
    signal_name, unit, sample_count)`` per signal; ``source`` reads the
    groups for a SampleCache and must be closed.
    """

    def __init__(self, source: "_JoinedSampleSource", signals: list) -> None:
        self.source = source
        self.signals = signals


class _JoinedSampleSource:
    """A bus log's recorder-decoded and DBC-decoded groups as one source."""

    def __init__(self, native, dbc, recovery_path, short_frames=None) -> None:
        self._native = native
        self._dbc = dbc
        self._recovery_path = recovery_path
        self._short_frames = short_frames or _ShortFrames()

    def _part(self, group: int):
        if group >= DBC_GROUP_BASE:
            return self._dbc, group - DBC_GROUP_BASE
        return self._native, group

    def read_groups(self, group_indices, channel_names=None):
        results = {}
        for source, base in ((self._native, 0), (self._dbc, DBC_GROUP_BASE)):
            mine = [
                g - base for g in group_indices
                if (g >= DBC_GROUP_BASE) == (base == DBC_GROUP_BASE)
            ]
            if source is None or not mine:
                continue
            for (group, name), parts in source.read_groups(mine, channel_names).items():
                if base == DBC_GROUP_BASE:
                    parts = [
                        (*self._short_frames.apply(group, name, ts, values, display), unit)
                        for ts, values, display, unit in parts
                    ]
                results[(group + base, name)] = parts
        return results

    def group_bytes(self, group: int) -> int:
        source, local = self._part(group)
        return source.group_bytes(local) if source is not None else 0

    def cycles(self, group: int) -> int:
        source, local = self._part(group)
        return source.cycles(local) if source is not None else 0

    def master(self, group: int, record_offset: int = 0, record_count=None):
        source, local = self._part(group)
        return source.master(local, record_offset, record_count)

    def first_timestamp(self, groups) -> float | None:
        """The earliest first time stamp of *groups*."""
        first = None
        for group in sorted(set(groups)):
            if self.cycles(group) <= 0:
                continue
            try:
                master = self.master(group, 0, 1)
            except Exception:
                continue
            if len(master):
                value = float(master[0])
                first = value if first is None else min(first, value)
        return first

    def close(self) -> None:
        for source in (self._native, self._dbc):
            if source is not None:
                source.close()
        remove_recovery_copy(self._recovery_path)
        self._recovery_path = None


class MDFCANReader:
    """
    Reads an ASAM MDF4 bus logging file and decodes signals with a
    :class:`DBCDecoder`.

    Two routes, chosen when the reader is made (``decodes_from_raw_frames``):

    - A log of raw frames alone: :meth:`iter_raw_batches` hands the
      ``CAN_DataFrame`` and ``LIN_Frame`` groups to the loader as the BLF
      reader does, in NumPy columns, and the loader decodes them in bulk --
      one pass over the file.
    - A mixed file, raw frames beside channels the recorder decoded itself:
      asammdf's ``extract_bus_logging`` (:meth:`open_decoded_sources`), with
      the recorder's channels and the decoded signals read lazily.

    ``python-can``'s ``MF4Reader`` remains behind :meth:`iter_raw_tuples` and
    :meth:`iter_frames_only`, the per-frame protocol the other readers share.

    Attributes
    ----------
    source_description : str
    has_raw_frames : bool  — always ``True``
    decodes_from_raw_frames : bool
    """

    has_raw_frames: bool = True
    supports_raw_frame_arrays: bool = True

    def __init__(self, mdf_path: str | Path, decoder: DBCDecoder | str | Path) -> None:
        self._path = Path(mdf_path)
        if isinstance(decoder, DBCDecoder) or (
            hasattr(decoder, "decode_frame") and hasattr(decoder, "dbc_path")
        ):
            self._decoder: DBCDecoder | None = decoder
            self._dbc_path = decoder.dbc_path
            decoder_messages = list(decoder.load_messages)
        else:
            self._decoder = None
            self._dbc_path = Path(decoder)
            decoder_messages = []
        fmt = "MF4" if self._path.suffix.lower() == ".mf4" else "MDF"
        self.source_description = (
            f"{fmt} bus log + DBC  ({self._path.name} / {self._dbc_path.name})"
        )
        # A log of raw frames alone is decoded as a BLF is: its frames read
        # once into the raw frame store, in bulk, and decoded there with
        # NumPy. A mixed file, whose recorder-decoded channels asammdf reads
        # lazily beside the frames, keeps asammdf's extraction.
        content = MDFReader.content_info(self._path)
        self.decodes_from_raw_frames = (
            content.has_raw_bus and not content.has_decoded_signals
        )
        self.load_warnings: list[str] = []
        # The load's cancel flag, once it has one: looked at between the
        # windows of records of every pass over the file (the bus-channel
        # scan, asammdf's extraction, the CAN Trace read, the short-frame
        # scan), each of which stops at the next look with LoadCancelled.
        self.cancel: CancelToken = NOT_CANCELLED
        self.load_messages: list[str] = [
            f"MDF bus logging: opening {fmt} file (raw CAN frames)…",
            f"DBC: {self._dbc_path.name}",
            "Fast path: raw frames read in bulk and decoded with NumPy, as a BLF is."
            if self.decodes_from_raw_frames else
            "Fast path: asammdf native one-pass bus extraction.",
        ] + decoder_messages

    def _new_error_kinds(self) -> ErrorKinds:
        """A fresh ``error_kinds`` for a pass over the frames: which error
        each error frame of that pass reports (core.can_errors)."""
        self.error_kinds = ErrorKinds()
        return self.error_kinds

    def _record_channel_error(
        self,
        group_name: str,
        channel_name: str,
        exc: BaseException | str,
    ) -> None:
        warning = _channel_failure_text(group_name, channel_name, exc)
        if warning not in self.load_warnings:
            self.load_warnings.append(warning)

    # ── Protocol iterator ─────────────────────────────────────────────────

    def __iter__(self) -> Iterator[DecodedSignalSample]:
        for _frame, samples in self.iter_with_frames():
            yield from samples

    def _messages(self):
        """Yield python-can messages while centralising MF4 error handling."""
        if not self._path.exists():
            raise MDFCANReadError(f"MDF file not found: {self._path}")

        try:
            reader = can.MF4Reader(str(self._path))
        except AttributeError:
            raise MDFCANReadError(
                "python-can's MF4Reader is not available.\n"
                "Ensure python-can >= 4.6 and asammdf >= 7.0 are installed."
            )
        except Exception as exc:
            raise MDFCANReadError(
                f"Failed to open MDF bus log '{self._path}': {exc}"
            ) from exc

        try:
            with reader:
                for msg in reader:
                    if hasattr(msg, "arbitration_id"):
                        yield msg
        except MDFCANReadError:
            raise
        except Exception as exc:
            raise MDFCANReadError(
                f"Error reading MDF bus log '{self._path}': {exc}"
            ) from exc

    def iter_raw_tuples(self):
        """Yield allocation-light tuples for LoadWorker's vectorized path.

        Decoding is deliberately omitted here.  LoadWorker groups these raw
        frames by channel and arbitration ID, then decodes each group with
        NumPy instead of calling cantools for every individual MF4 frame.
        """
        for msg in self._messages():
            data = bytes(msg.data or b"")
            raw_ch = getattr(msg, "channel", None)
            channel = int(raw_ch) if isinstance(raw_ch, (int, float)) else 255
            is_rx = getattr(msg, "is_rx", None)
            direction = 0 if is_rx is True else 1 if is_rx is False else 2
            yield (
                float(msg.timestamp),
                channel,
                int(msg.arbitration_id),
                int(getattr(msg, "dlc", len(data))),
                direction,
                bool(getattr(msg, "is_extended_id", False)),
                bool(getattr(msg, "is_fd", False)),
                data,
            )

    def iter_frames_only(self) -> Iterator[RawFrame]:
        """Yield raw frames without per-frame DBC decoding."""
        for ts, ch, arb_id, dlc, direction, is_ext, is_fd, data in self.iter_raw_tuples():
            yield RawFrame(
                timestamp=ts,
                channel=None if ch == 255 else ch,
                arbitration_id=arb_id,
                is_extended_id=is_ext,
                is_fd=is_fd,
                dlc=dlc,
                data=data,
                direction=("Rx", "Tx", "Unknown")[direction],
            )

    #: The frames arrive one bus group at a time, so a file with a group per
    #: channel is not in time order across groups: the loader sorts the store.
    frames_in_group_order: bool = True

    def iter_raw_batches(self, batch_size: int = 16_384):
        """Yield the raw CAN and LIN frames as the BLF reader yields them.

        ``(base_ts, timestamps, channels, arb_ids, dlcs, directions, flags,
        data_block)``: NumPy columns, time stamps relative to *base_ts* -- the
        earliest first time stamp of the bus groups -- and 64 payload bytes a
        row, in batches of at most *batch_size* rows. The records are read a
        chunk at a time (_TRACE_CHUNK_RECORDS), each from its own blocks, so a
        group holding every frame of a long log is never held whole.

        This is the route of a log of raw frames alone: the loader drains the
        batches into the raw frame store and decodes them with NumPy, as it
        does a BLF, instead of asammdf's extraction, which read the file once
        per database and then once more for the frame lengths. A group that
        cannot be read is reported in load_warnings and left out, as the CAN
        Trace has always had it.
        """
        try:
            import asammdf
        except ImportError as exc:
            raise MDFCANReadError("asammdf is required for MF4 bus decoding.") from exc
        if not self._path.exists():
            raise MDFCANReadError(f"MDF file not found: {self._path}")
        source, recovery_path = self._open_source(asammdf)
        try:
            base_ts = self._first_bus_timestamp(source)
            if base_ts is None:
                return
            columns = itertools.chain(
                self._raw_frame_columns(source, self._record_channel_error,
                                        self._new_error_kinds()),
                self._raw_lin_frame_columns(source, self._record_channel_error),
            )
            for chunk in columns:
                yield from _frame_batches(base_ts, batch_size, *chunk)
        finally:
            try:
                source.close()
            except Exception:
                pass
            remove_recovery_copy(recovery_path)

    @staticmethod
    def _first_bus_timestamp(source) -> float | None:
        """The earliest first time stamp of the CAN and LIN frame groups."""
        first = None
        for group_idx, group in enumerate(source.groups):
            names = {getattr(channel, "name", "") for channel in group.channels}
            if not names & _FRAME_ROOTS:
                continue
            cycles = int(
                getattr(getattr(group, "channel_group", None), "cycles_nr", 0) or 0
            )
            if cycles <= 0:
                continue
            try:
                master = source.get_master(group_idx, record_offset=0, record_count=1)
            except Exception:
                continue
            if len(master):
                value = float(master[0])
                first = value if first is None else min(first, value)
        return first

    def iter_decoded_channel_arrays(
        self,
        channel_config,
        progress=None,
        metadata_ready=None,
        raw_frame_batch=None,
    ):
        """Decode signals and expose raw CAN records through bulk arrays."""
        yield from self._bus_decode(
            channel_config, progress, metadata_ready, raw_frame_batch,
            hand_over=False,
        )

    def open_decoded_sources(
        self,
        channel_config,
        progress=None,
        metadata_ready=None,
        raw_frame_batch=None,
    ) -> "BusDecodeSources":
        """
        Decode as :meth:`iter_decoded_channel_arrays` does, but read nothing back.

        asammdf writes its decoded signals to a temporary file of its own. The
        returned sources keep that decoded MDF (and any recorder-decoded
        groups) open for a SampleCache, which reads a signal's group the first
        time the signal is used. The CAN Trace's frames still arrive through
        *raw_frame_batch* before this returns.
        """
        decode = self._bus_decode(
            channel_config, progress, metadata_ready, raw_frame_batch,
            hand_over=True,
        )
        handles = next(decode)
        decode.close()
        try:
            return self._lazy_sources(handles, channel_config)
        except BaseException:
            handles.close()
            raise

    def _lazy_sources(self, handles, channel_config) -> "BusDecodeSources":
        native = (
            MDFSampleSource(handles.native_source, None, self._record_channel_error)
            if handles.native_source is not None else None
        )
        dbc = (
            MDFSampleSource(handles.extracted, None, self._record_channel_error)
            if handles.extracted is not None else None
        )
        handles.native_source = handles.extracted = None   # the sources own them
        signals = []
        for group_idx, group_name, channels, cycles in (native.groups if native else ()):
            for _ch_idx, signal_name, unit in channels:
                signals.append((group_idx, None, group_name, 0, signal_name, unit, cycles))
        j1939_groups = handles.j1939_groups
        short_frames = handles.short_frames
        for group_idx, _name, channels, group_cycles in (dbc.groups if dbc else ()):
            if group_idx in j1939_groups and j1939_groups[group_idx] is None:
                continue
            for _ch_idx, signal_name, unit in channels:
                cycles = short_frames.count(group_idx, signal_name, group_cycles)
                if group_cycles and not cycles:
                    continue   # in no frame long enough to hold it
                meta = handles.metadata_by_key.get((group_idx, signal_name))
                if meta is None and group_idx in j1939_groups:
                    channel, message_name, message_id = j1939_groups[group_idx]
                elif meta is None:
                    channel, message_name, message_id = self._decoded_group_metadata(
                        dbc._mdf, group_idx, signal_name, channel_config
                    )
                else:
                    channel, message_name, message_id, _signal, unit = meta
                signals.append((
                    DBC_GROUP_BASE + group_idx, channel, message_name,
                    message_id, signal_name, unit, cycles,
                ))
        return BusDecodeSources(
            _JoinedSampleSource(native, dbc, handles.recovery_path, short_frames),
            signals,
        )

    def _open_source(self, asammdf):
        """Open the file with asammdf, or a bounded copy of a damaged one.

        Returns the handle and the copy's path (None when the file opened as
        it is); the copy's warnings go to load_warnings. The bus-logging map
        asammdf builds on open is left unbuilt: it reads every frame of every
        bus group, and nothing here needs it.
        """
        try:
            source = asammdf.MDF(
                str(self._path), use_display_names=False,
                process_bus_logging=False,
            )
            return source, None
        except Exception as original_exc:
            recovery_path, warnings = make_bounded_mdf4_copy(self._path)
            if recovery_path is None:
                raise original_exc
            self.load_warnings.extend(warnings)
            source = asammdf.MDF(
                str(recovery_path), use_display_names=False,
                process_bus_logging=False,
            )
            return source, recovery_path

    def _bus_decode(
        self,
        channel_config,
        progress,
        metadata_ready,
        raw_frame_batch,
        hand_over: bool,
    ):
        """
        The decode itself. With *hand_over*, once the signal list is known and
        the CAN Trace is loaded, yield one _BusDecodeHandles and leave the
        decoded MDFs open for the caller; otherwise yield the arrays.
        """
        handed_over = False
        try:
            import asammdf
        except ImportError as exc:
            raise MDFCANReadError("asammdf is required for MF4 bus decoding.") from exc

        # asammdf takes one dict keyed by bus type, so CAN and LIN databases
        # go in together and are extracted in a single pass over the file.
        # Keying by bus is what stops a LIN database being offered to CAN
        # extraction (and vice versa) — the two buses number their channels
        # independently, so a flat list would cross-apply on channel number.
        databases: dict[str, list[tuple[str, int]]] = {}
        if channel_config is not None:
            for bus in (BusType.CAN, BusType.LIN):
                pairs = channel_config.databases_for_bus(bus)
                if pairs:
                    databases[bus.value] = pairs
        if not databases:
            databases = {BusType.CAN.value: [(str(self._dbc_path), 0)]}

        source = native_source = extracted = None
        recovery_path = None
        raw_executor = None
        raw_future = None
        self.raw_trace_error = ""
        self.dbc_extraction_failed = False

        def checked_progress(current, total):
            # asammdf calls this between two fragments of a group; a
            # LoadCancelled raised here ends the extraction there.
            self.cancel.check()
            if progress is not None:
                progress(current, total)
        try:
            source, recovery_path = self._open_source(asammdf)
            active_path = recovery_path or self._path
            # asammdf decodes a raw group a fragment at a time, holding a few
            # times the fragment in memory; its default 256 MB fragment made
            # that over a gigabyte. A smaller one costs a little time.
            configure = getattr(source, "configure", None)
            if configure is not None:
                configure(read_fragment_size=_EXTRACT_FRAGMENT_BYTES)

            # A mixed MDF contains two independent signal sources:
            #
            #   1. engineering channels already decoded by the recorder
            #   2. raw CAN_DataFrame groups that can be decoded with the DBC
            #
            # Keep the recorder-decoded channels as the primary source.  The
            # previous routing selected only ``extract_bus_logging()`` whenever
            # a DBC was configured, which made all existing engineering
            # channels disappear.  Use a normal-display-name MDF handle here
            # so these channels have exactly the same names as MDFReader gives
            # them when the same file is loaded without a database.
            native_metadata_rows = []
            try:
                has_native_groups = any(
                    not MDFReader._is_raw_can_group(group)
                    and MDFReader._group_has_decoded_signals(group)
                    for group in source.groups
                )
                if has_native_groups:
                    native_source = asammdf.MDF(
                        str(active_path), process_bus_logging=False
                    )
                    native_metadata_rows = [
                        (None, group_name, 0, signal_name, unit)
                        for group_name, signal_name, unit
                        in MDFReader._channel_metadata(native_source)
                    ]
            except Exception:
                # Do not prevent raw-CAN/DBC decoding when an unusual MDF
                # exposes engineering metadata that cannot be reopened through
                # the regular decoded-channel view.
                if native_source is not None:
                    try:
                        native_source.close()
                    except Exception:
                        pass
                    native_source = None
                native_metadata_rows = []

            if raw_frame_batch is not None:
                # Raw CAN arrays are independent from the extracted decoded
                # MDF. Read them through a second lazy MDF handle so payload
                # materialisation overlaps native DBC extraction instead of
                # becoming another sequential loading phase.
                raw_executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="osvanta-mf4-trace",
                )
                raw_future = raw_executor.submit(
                    self._load_raw_frame_arrays,
                    asammdf,
                    raw_frame_batch,
                )
            # Expand the analyzer's "All Channels" fallback to the concrete bus
            # channels discovered by asammdf.  This prevents a channel-specific
            # database and the fallback database from both decoding the same bus.
            if channel_config is not None:
                try:
                    bus_channels = _bus_channels(source, self.cancel)
                    for bus in (BusType.CAN, BusType.LIN):
                        discovered = bus_channels.get(bus.value, ())
                        concrete = []
                        for channel in discovered:
                            path = channel_config.dbc_path_for(bus, int(channel))
                            if path:
                                concrete.append((path, int(channel)))
                        if concrete:
                            databases[bus.value] = list(dict.fromkeys(concrete))
                except Exception:
                    pass
            try:
                extracted = source.extract_bus_logging(
                    database_files=databases,
                    ignore_value2text_conversion=False,
                    progress=checked_progress,
                )
            except Exception as exc:
                # Recorder-decoded engineering groups are independent of the
                # raw CAN payload groups. A corrupt raw DataBytes/VLSD block
                # must not discard those readable native signals.
                self._record_channel_error(
                    "DBC extraction", "raw CAN groups", exc
                )
                self.dbc_extraction_failed = True
                extracted = None

            # The hierarchy is available from decoded MDF metadata before any
            # sample arrays are selected. Hand it to the GUI immediately so
            # signal discovery tracks native asammdf extraction time.
            metadata_by_key = {}
            dbc_metadata_rows = []
            native_message_names = {
                message_name for _channel, message_name, _message_id,
                _signal_name, _unit in native_metadata_rows
            }
            j1939_groups = (
                self._j1939_group_identities(extracted, channel_config)
                if extracted is not None else {}
            )
            # A sender on two priorities: asammdf writes a group per frame
            # ID, each holding all of the sender's frames. Read one; the
            # others only name their frames in the CAN Trace.
            sender_copies = (
                self._repeated_j1939_senders(extracted, j1939_groups)
                if extracted is not None else {}
            )
            for group_idx in sender_copies:
                j1939_groups[group_idx] = None
            short_frames = _ShortFrames()
            if extracted is not None:
                try:
                    short_frames = self._find_short_frames(
                        source, extracted, channel_config, j1939_groups
                    )
                except Exception as exc:
                    # Never a reason to lose the decode: the signals keep
                    # what asammdf decoded, padding included.
                    self._record_channel_error("Short frames", "DataLength", exc)
                if short_frames.frames:
                    named = ", ".join(sorted(short_frames.messages)[:5])
                    more = (
                        f" and {len(short_frames.messages) - 5} more"
                        if len(short_frames.messages) > 5 else ""
                    )
                    self.load_warnings.append(
                        f"{short_frames.frames:,} frame(s) were shorter than the "
                        f"message they matched ({named}{more}). Signals past the end "
                        "of those frames got no value — usually a database assigned "
                        "to the wrong channel."
                    )
            for group_idx, group in enumerate(
                extracted.groups if extracted is not None else ()
            ):
                if group_idx in j1939_groups and j1939_groups[group_idx] is None:
                    continue
                group_cycles = int(
                    getattr(getattr(group, "channel_group", None), "cycles_nr", 0) or 0
                )
                for ch_idx, decoded_channel in enumerate(group.channels):
                    signal_name = (
                        getattr(decoded_channel, "name", None) or f"Ch{ch_idx}"
                    )
                    if getattr(decoded_channel, "channel_type", -1) == 1:
                        continue
                    if signal_name.lower() in ("time", "t", "timestamps"):
                        continue
                    if group_cycles and not short_frames.count(
                        group_idx, signal_name, group_cycles
                    ):
                        continue   # in no frame long enough to hold it
                    unit = str(getattr(decoded_channel, "unit", "") or "")
                    if group_idx in j1939_groups:
                        channel, message_name, message_id = j1939_groups[group_idx]
                    else:
                        channel, message_name, message_id = self._decoded_group_metadata(
                            extracted, group_idx, signal_name, channel_config
                        )
                    # Normally DBC signals have a concrete CAN channel and
                    # therefore cannot collide with recorder-decoded CH?
                    # signals.  Keep both visible even when malformed metadata
                    # prevents channel recovery and the acquisition names match.
                    if channel is None and message_name in native_message_names:
                        message_name = f"{message_name} (DBC)"
                    meta = (
                        channel,
                        message_name,
                        message_id,
                        signal_name,
                        unit,
                    )
                    metadata_by_key[(group_idx, signal_name)] = meta
                    dbc_metadata_rows.append(meta)

            # The worker uses only DBC-derived message identities to label raw
            # CAN Trace rows. Native decoded groups are intentionally excluded.
            self.dbc_trace_message_names = {
                (channel, int(message_id)): message_name
                for channel, message_name, message_id, _signal_name, _unit
                in dbc_metadata_rows
            }
            for channel, message_name, frame_id in sender_copies.values():
                self.dbc_trace_message_names.setdefault(
                    (channel, int(frame_id)), message_name
                )

            if metadata_ready is not None:
                # Existing decoded channels are intentionally listed first;
                # DBC-derived channels are appended under their CAN channel.
                metadata_ready(native_metadata_rows + dbc_metadata_rows)

            if hand_over:
                if raw_future is not None:
                    try:
                        raw_future.result()
                    except Exception as exc:
                        self.raw_trace_error = str(exc)
                handles = _BusDecodeHandles(
                    native_source, extracted, recovery_path,
                    j1939_groups, metadata_by_key, short_frames,
                )
                handed_over = True
                yield handles
                return

            # Yield the recorder-decoded arrays first.  Their key layout is the
            # established MDFReader layout: CH? / acquisition-group / signal.
            # DBC-decoded arrays follow under CHn / message / signal, so both
            # sources remain independently selectable even when names match.
            if native_source is not None:
                for old_meta, ts_arr, num_arr, disp_list in MDFReader._iter_arrays(
                    native_source,
                    batch_all_groups=True,
                    channel_error=self._record_channel_error,
                ):
                    group_name, signal_name, unit = old_meta
                    yield (
                        (None, group_name, 0, signal_name, unit),
                        ts_arr,
                        num_arr,
                        disp_list,
                    )

            if extracted is not None:
                for group_idx, old_meta, ts_arr, num_arr, disp_list in \
                        MDFReader._iter_arrays(
                            extracted,
                            include_group_index=True,
                            batch_all_groups=True,
                            channel_error=self._record_channel_error,
                        ):
                    if group_idx in j1939_groups and j1939_groups[group_idx] is None:
                        continue
                    signal_name = old_meta[1]
                    unit = old_meta[2]
                    ts_arr, num_arr, disp_list = short_frames.apply(
                        group_idx, signal_name, ts_arr, num_arr, disp_list
                    )
                    if not len(ts_arr) and short_frames.has(group_idx):
                        continue   # in no frame long enough to hold it
                    meta = metadata_by_key.get((group_idx, signal_name))
                    if meta is None and group_idx in j1939_groups:
                        channel, message_name, message_id = j1939_groups[group_idx]
                    elif meta is None:
                        channel, message_name, message_id = self._decoded_group_metadata(
                            extracted, group_idx, signal_name, channel_config
                        )
                    else:
                        channel, message_name, message_id, _name, metadata_unit = meta
                        if not unit:
                            unit = metadata_unit
                    yield (
                        (channel, message_name, message_id, signal_name, unit),
                        ts_arr,
                        num_arr,
                        disp_list,
                    )

            if raw_future is not None:
                try:
                    raw_future.result()
                except Exception as exc:
                    # A trace-only failure must not discard a successful native
                    # signal decode or force the much slower compatibility path.
                    self.raw_trace_error = str(exc)
        except MDFCANReadError:
            raise
        except Exception as exc:
            raise MDFCANReadError(
                f"asammdf bus extraction failed for '{self._path}': {exc}"
            ) from exc
        finally:
            if raw_executor is not None:
                raw_executor.shutdown(wait=True, cancel_futures=False)
            # Handed over, the decoded MDFs and the recovery copy belong to the
            # caller; the raw-frame handle is done with either way.
            for mdf in ((source,) if handed_over else (extracted, native_source, source)):
                if mdf is not None:
                    try:
                        mdf.close()
                    except Exception:
                        pass
            if not handed_over:
                remove_recovery_copy(recovery_path)

    def _load_raw_frame_arrays(self, asammdf, callback) -> int:
        raw_source = None

        def checked(*columns):
            # On the trace thread: a LoadCancelled raised here ends the read
            # at this window of records, and the thread with it.
            self.cancel.check()
            callback(*columns)

        try:
            raw_source = asammdf.MDF(
                str(self._path), use_display_names=False,
                process_bus_logging=False,
            )
            total = self._emit_raw_frame_arrays(
                raw_source, checked, self._record_channel_error,
                self._new_error_kinds(),
            )
            total += self._emit_raw_lin_frame_arrays(
                raw_source, checked, self._record_channel_error
            )
            return total
        finally:
            if raw_source is not None:
                try:
                    raw_source.close()
                except Exception:
                    pass

    @staticmethod
    def _emit_raw_frame_arrays(source, callback, channel_error=None,
                               error_kinds=None) -> int:
        """Hand each chunk of the CAN frame groups to *callback*.

        The columns of :meth:`_raw_frame_columns`; returns the frames handed.
        """
        total = 0
        for columns in MDFCANReader._raw_frame_columns(source, channel_error,
                                                       error_kinds):
            callback(*columns)
            total += len(columns[0])
        return total

    @staticmethod
    def _raw_frame_columns(source, channel_error=None, error_kinds=None):
        """Yield each MDF ``CAN_DataFrame`` group a chunk of records at a time.

        As ``(timestamps, channels, arb_ids, dlcs, directions, flags,
        data_rows)`` NumPy columns, the payload rows as the file holds them.
        ``CAN_ErrorFrame`` and ``CAN_RemoteFrame`` groups (ASAM MDF bus
        logging) are read the same way, their frames flagged FLAG_ERROR and
        FLAG_REMOTE; neither carries data, and either may lack the ID. Which
        error an error frame reports (``ErrorType``) is added to
        *error_kinds* (core.can_errors.ErrorKinds), if one is given.
        """
        for group_idx, group in enumerate(source.groups):
            parent_idx = root = None
            for channel_idx, channel in enumerate(group.channels):
                name = getattr(channel, "name", "") or ""
                if name in _CAN_FRAME_ROOTS:
                    parent_idx, root = channel_idx, name
                    break
            if parent_idx is None:
                continue
            kind_flag = _CAN_FRAME_ROOTS[root]
            group_name = MDFReader._group_name(source, group_idx)
            try:
                # A chunk of records at a time: a group can hold every
                # frame of a long log, far more than fits in memory.
                for signal in _record_chunks(source, group_idx, parent_idx, group):
                    samples = np.asarray(signal.samples)
                    field_names = samples.dtype.names or ()

                    def field(suffix, required=True):
                        exact = f"{root}.{suffix}"
                        name = exact if exact in field_names else next(
                            (item for item in field_names if item.endswith(f".{suffix}")),
                            None,
                        )
                        if name is None:
                            if required:
                                raise MDFCANReadError(
                                    f"Raw CAN channel '{exact}' is missing from "
                                    f"group {group_idx}."
                                )
                            return None
                        return samples[name]

                    timestamps = np.asarray(signal.timestamps, dtype=np.float64)
                    count = len(timestamps)
                    data_frame = kind_flag == 0
                    channels = field("BusChannel")
                    arb_ids = field("ID", required=data_frame)
                    if arb_ids is None:
                        arb_ids = np.zeros(count, dtype=np.uint32)
                    data_rows = field("DataBytes", required=data_frame)
                    if data_rows is None or kind_flag == FLAG_REMOTE:
                        data_rows = np.zeros((count, 8), dtype=np.uint8)
                    data_lengths = field("DataLength", required=False)
                    if data_lengths is None:
                        data_lengths = field("DLC", required=data_frame)
                    if data_lengths is None:
                        data_lengths = np.zeros(count, dtype=np.uint8)
                    directions = field("Dir", required=False)
                    if directions is None:
                        directions = np.full(len(samples), 2, dtype=np.uint8)
                    ide = field("IDE", required=False)
                    if ide is None:
                        ide = np.asarray(arb_ids, dtype=np.uint32) > 0x7FF
                    edl = field("EDL", required=False)
                    if edl is None:
                        edl = np.zeros(len(samples), dtype=np.uint8)
                    flags = (
                        (np.asarray(ide, dtype=np.uint8) & np.uint8(1))
                        | ((np.asarray(edl, dtype=np.uint8) & np.uint8(1)) << np.uint8(1))
                        | np.uint8(kind_flag)
                    )
                    brs = field("BRS", required=False)
                    if brs is not None:
                        flags |= (np.asarray(brs, dtype=np.uint8) & np.uint8(1)) * np.uint8(FLAG_BRS)

                    if error_kinds is not None and kind_flag == FLAG_ERROR:
                        error_types = field("ErrorType", required=False)
                        error_kinds.extend(
                            timestamps,
                            mdf_kinds(error_types) if error_types is not None
                            else np.zeros(count, dtype=np.uint8),
                        )

                    yield (
                        timestamps,
                        channels,
                        arb_ids,
                        data_lengths,
                        directions,
                        flags,
                        data_rows,
                    )
            except Exception as exc:
                if channel_error is None:
                    raise
                channel_error(group_name, root, exc)

    @staticmethod
    def _emit_raw_lin_frame_arrays(source, callback, channel_error=None) -> int:
        """Hand each chunk of the LIN frame groups to *callback*.

        The columns of :meth:`_raw_lin_frame_columns`; returns the frames handed.
        """
        total = 0
        for columns in MDFCANReader._raw_lin_frame_columns(source, channel_error):
            callback(*columns)
            total += len(columns[0])
        return total

    @staticmethod
    def _raw_lin_frame_columns(source, channel_error=None):
        """
        Yield each MDF ``LIN_Frame`` group a chunk of records at a time, as
        the columns of :meth:`_raw_frame_columns`.

        LIN frames go into the same trace store as CAN rather than a store of
        their own: a 6-bit LIN ID fits the uint32 arbitration-ID column, a LIN
        payload is at most 8 of the 64 available bytes, and the bus is carried
        by a single previously unused flag bit. Nothing in the record layout
        changes.

        LIN has no equivalent of IDE, EDL or direction — every frame is
        standard-ID, non-FD, and the ASAM LIN_Frame structure has no Dir field,
        so direction is reported as Unknown rather than invented.
        """
        for group_idx, group in enumerate(source.groups):
            parent_idx = None
            for channel_idx, channel in enumerate(group.channels):
                if (getattr(channel, "name", "") or "") == "LIN_Frame":
                    parent_idx = channel_idx
                    break
            if parent_idx is None:
                continue
            group_name = MDFReader._group_name(source, group_idx)
            try:
                # A chunk of records at a time: a group can hold every
                # frame of a long log, far more than fits in memory.
                for signal in _record_chunks(source, group_idx, parent_idx, group):
                    samples = np.asarray(signal.samples)
                    field_names = samples.dtype.names or ()

                    def field(suffix, required=True):
                        exact = f"LIN_Frame.{suffix}"
                        name = exact if exact in field_names else next(
                            (item for item in field_names if item.endswith(f".{suffix}")),
                            None,
                        )
                        if name is None:
                            if required:
                                raise MDFCANReadError(
                                    f"Raw LIN channel '{exact}' is missing from "
                                    f"group {group_idx}."
                                )
                            return None
                        return samples[name]

                    timestamps = np.asarray(signal.timestamps, dtype=np.float64)
                    arb_ids = field("ID")
                    data_rows = field("DataBytes")
                    count = len(timestamps)

                    channels = field("BusChannel", required=False)
                    if channels is None:
                        # Single-bus recorders may omit BusChannel entirely.
                        channels = np.ones(count, dtype=np.uint8)
                    data_lengths = field("DataLength", required=False)
                    if data_lengths is None:
                        data_lengths = field("ReceivedDataByteCount", required=False)
                    if data_lengths is None:
                        data_lengths = np.full(count, 8, dtype=np.uint8)
                    directions = field("Dir", required=False)
                    if directions is None:
                        directions = np.full(count, 2, dtype=np.uint8)

                    flags = np.full(count, FLAG_LIN, dtype=np.uint8)

                    yield (
                        timestamps,
                        channels,
                        arb_ids,
                        data_lengths,
                        directions,
                        flags,
                        data_rows,
                    )
            except Exception as exc:
                if channel_error is None:
                    raise
                channel_error(group_name, "LIN_Frame", exc)

    @staticmethod
    def _repeated_j1939_senders(extracted, j1939_groups) -> dict[int, tuple]:
        """
        The J1939 groups that repeat an earlier group's frames, with their
        identities.

        asammdf writes a J1939 group per frame ID but fills it with every frame
        of that PGN and source address, whatever its priority, so a sender on
        two priorities gets two groups holding the same frames, and every
        sample would load twice. A group is a copy when an earlier one has its
        channel, message, PGN and source address and as many samples; groups
        that differ in length are both kept, as before.
        """
        first: dict[tuple, int] = {}
        copies: dict[int, tuple] = {}
        for group_idx in sorted(j1939_groups):
            identity = j1939_groups[group_idx]
            if identity is None:
                continue
            channel, message_name, frame_id = identity
            pgn, sa = _j1939_pgn_and_sa(np.array([frame_id], dtype=np.int64))
            key = (channel, message_name, int(pgn[0]), int(sa[0]))
            channel_group = getattr(extracted.groups[group_idx], "channel_group", None)
            cycles = int(getattr(channel_group, "cycles_nr", 0) or 0)
            if first.get(key) == cycles:
                copies[group_idx] = identity
            else:
                first.setdefault(key, cycles)
        return copies

    def _find_short_frames(self, source, extracted, channel_config, j1939_groups) -> _ShortFrames:
        """
        Find the samples asammdf decoded from frames too short for them.

        Each CAN group asammdf decoded holds one message's frames from one bus:
        those with its frame ID, or for J1939 its PGN and source address. A
        LIN group holds every frame with its frame ID, from all bus channels;
        the other buses' frames are left out of it as frames holding nothing.
        The raw frames of that message shorter than it are read (ID, length
        and time only), and a decoded sample came from a short frame when one
        of them has its time stamp: asammdf copies the raw time stamps as they
        are. Only short frames are kept, and another LIN bus's, so memory
        follows how many there are, not the length of the log.
        """
        short = _ShortFrames()
        # By key: the message's name and length, and the length below which
        # a frame leaves out one of its signals or falls short of it.
        messages: dict[tuple, tuple[str, int, int]] = {}
        group_keys: dict[int, tuple[tuple, dict[str, int]]] = {}
        for group_idx, group in enumerate(extracted.groups):
            if group_idx in j1939_groups and j1939_groups[group_idx] is None:
                continue
            names = [
                channel.name for channel in group.channels
                if getattr(channel, "channel_type", -1) != 1
                and channel.name.lower() not in ("time", "t", "timestamps")
            ]
            if not names:
                continue
            channel, message_name, message_id = self._decoded_group_metadata(
                extracted, group_idx, names[0], channel_config
            )
            if channel is None or channel[0] not in (BusType.CAN, BusType.LIN):
                continue
            if channel[0] is BusType.LIN:
                frame_id, extended = message_id, False
                key = ("lin", channel[1], message_id)
            elif group_idx in j1939_groups:
                frame_id, extended = j1939_groups[group_idx][2], True
                pgn, sa = _j1939_pgn_and_sa(np.array([frame_id], dtype=np.int64))
                key = ("j1939", channel[1], int(pgn[0]), int(sa[0]))
            else:
                frame_id = message_id
                extended = self._decoded_group_extended(extracted, group_idx, message_id)
                key = ("id", channel[1], message_id, extended)
            message = self._database_message(
                channel, message_name, frame_id, extended, channel_config
            )
            if message is None:
                continue
            needed = {
                signal.name: _bytes_needed(signal)
                for signal in message.signals if signal.name in names
            }
            length = int(message.length or 0)
            limit = max([length, *needed.values()])
            if key in messages:
                limit = max(limit, messages[key][2])
            messages[key] = (message.name, length, limit)
            group_keys[group_idx] = (key, needed)
        if not group_keys:
            return short

        found = self._short_raw_frames(source, messages, self.cancel)
        for key, (_times, lengths, own) in found.items():
            name, length, _limit = messages[key]
            count = int(((lengths < length) & own).sum())
            if count:
                short.frames += count
                short.messages.add(name)
        for group_idx, (key, needed) in group_keys.items():
            if key not in found:
                continue
            times, lengths, own = found[key]
            master = np.asarray(extracted.get_master(group_idx), dtype=np.float64)
            at = np.minimum(np.searchsorted(times, master), len(times) - 1)
            hit = times[at] == master
            if not hit.any():
                continue
            # A frame not among those found held the whole message; one from
            # another LIN bus holds none of it.
            sample_lengths = np.full(len(master), 255, dtype=np.uint8)
            sample_lengths[hit] = np.where(own, lengths, 0)[at[hit]]
            shortest = int(sample_lengths.min())
            if any(need > shortest for need in needed.values()):
                short.add(group_idx, sample_lengths, needed)
        return short

    @staticmethod
    def _short_raw_frames(
        source, messages, cancel: CancelToken = NOT_CANCELLED
    ) -> dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        By key of *messages*: its raw frames shorter than its limit, and for
        LIN those of another bus, as their time stamps in order, their lengths
        and whether each is on the key's own bus. Frames are matched to a key
        as asammdf matches them to a message: by bus, frame ID and IDE, for
        J1939 by bus, PGN and source address, and for LIN by frame ID alone. A
        group without ``DataLength`` is skipped: its frames' lengths are
        unknown.
        """
        def code(key) -> int:
            # One number per key: the bus above, then the frame ID and IDE,
            # or for J1939 the PGN and source address.
            kind, bus, first, second = key
            if kind == "id":
                return (int(bus) << 32) | (int(second) << 31) | int(first)
            return (int(bus) << 32) | (int(first) << 8) | int(second)

        # By kind: the keys' numbers in order, their limits and the keys.
        tables = {}
        for kind in ("id", "j1939"):
            keys = sorted((key for key in messages if key[0] == kind), key=code)
            if keys:
                tables[kind] = (
                    np.asarray([code(key) for key in keys], dtype=np.uint64),
                    np.asarray([messages[key][2] for key in keys], dtype=np.int64),
                    keys,
                )
        # LIN by frame ID: the key of each bus with a message for it.
        lin_keys: dict[int, list[tuple]] = {}
        for key in messages:
            if key[0] == "lin":
                lin_keys.setdefault(key[2], []).append(key)

        collected: dict[tuple, list] = {}
        for group_idx, group in enumerate(getattr(source, "groups", ())):
            names = [getattr(channel, "name", "") for channel in group.channels]
            if {
                "CAN_DataFrame.BusChannel", "CAN_DataFrame.ID", "CAN_DataFrame.DataLength",
            } <= set(names):
                if not tables:
                    continue
                lin = False
                wanted = ["CAN_DataFrame.ID", "CAN_DataFrame.DataLength",
                          "CAN_DataFrame.BusChannel"]
                if "CAN_DataFrame.IDE" in names:
                    wanted.append("CAN_DataFrame.IDE")
            elif {"LIN_Frame.ID", "LIN_Frame.DataLength"} <= set(names):
                if not lin_keys:
                    continue
                lin = True
                wanted = ["LIN_Frame.ID", "LIN_Frame.DataLength"]
                if "LIN_Frame.BusChannel" in names:
                    wanted.append("LIN_Frame.BusChannel")
            else:
                continue
            cycles = int(getattr(group.channel_group, "cycles_nr", 0) or 0)
            for offset in range(0, cycles, _TRACE_CHUNK_RECORDS):
                cancel.check()
                # The columns and their time stamps in one pass over the
                # records; the payloads are never read.
                signals = source.select(
                    [(name, group_idx, names.index(name)) for name in wanted],
                    record_offset=offset,
                    record_count=min(_TRACE_CHUNK_RECORDS, cycles - offset),
                )
                ids, lengths = (np.asarray(signal.samples) for signal in signals[:2])
                ids = ids.astype(np.uint64)
                if len(signals) > 2:
                    buses = np.asarray(signals[2].samples).astype(np.uint64)
                else:
                    buses = np.ones(len(ids), dtype=np.uint64)   # as asammdf has it
                if not lin:
                    if len(signals) > 3:
                        ide = np.asarray(signals[3].samples).astype(np.uint64) & np.uint64(1)
                    else:
                        ide = (ids >> np.uint64(31)) & np.uint64(1)
                ids &= np.uint64(0x1FFFFFFF)
                lengths = lengths.astype(np.int64)
                times = np.asarray(signals[0].timestamps, dtype=np.float64)
                if lin:
                    for frame_id, keys in lin_keys.items():
                        of_id = ids == np.uint64(frame_id)
                        if not of_id.any():
                            continue
                        for key in keys:
                            own = buses == np.uint64(key[1])
                            rows = of_id & (~own | (lengths < messages[key][2]))
                            if rows.any():
                                collected.setdefault(key, []).append(
                                    (times[rows], lengths[rows], own[rows])
                                )
                    continue
                for kind, (codes_sorted, limits_sorted, keys_sorted) in tables.items():
                    if kind == "id":
                        codes = (buses << np.uint64(32)) | (ide << np.uint64(31)) | ids
                    else:
                        pgn, sa = _j1939_pgn_and_sa(ids)
                        codes = (buses << np.uint64(32)) | (pgn << np.uint64(8)) | sa
                    at = np.minimum(np.searchsorted(codes_sorted, codes), len(codes_sorted) - 1)
                    rows = (codes_sorted[at] == codes) & (lengths < limits_sorted[at])
                    if not rows.any():
                        continue
                    for position in np.unique(at[rows]).tolist():
                        mine = rows & (at == position)
                        collected.setdefault(keys_sorted[position], []).append(
                            (times[mine], lengths[mine], np.ones(int(mine.sum()), dtype=bool))
                        )

        found = {}
        for key, parts in collected.items():
            times = np.concatenate([part[0] for part in parts])
            lengths = np.concatenate([part[1] for part in parts])
            own = np.concatenate([part[2] for part in parts])
            order = np.argsort(times, kind="stable")
            found[key] = (times[order], lengths[order].astype(np.uint8), own[order])
        return found

    @staticmethod
    def _decoded_group_extended(extracted, group_idx, message_id) -> bool:
        """Whether asammdf decoded *group_idx* from extended frames
        (``EXT=True`` in its names); by the ID's size when it does not say."""
        channel_group = getattr(extracted.groups[group_idx], "channel_group", None)
        source = getattr(channel_group, "acq_source", None)
        text = (f"{getattr(source, 'path', '') or ''} "
                f"{getattr(channel_group, 'acq_name', '') or ''}")
        match = re.search(r"\bEXT=(True|False)\b", text, re.IGNORECASE)
        if match:
            return match.group(1).lower() == "true"
        return message_id > 0x7FF

    def _database_message(self, channel, message_name, frame_id, extended, channel_config):
        """The database message asammdf decoded *frame_id* on *channel* as."""
        if channel_config is not None:
            decoder = channel_config.decoder_for(*channel)
        else:
            decoder = self.decoder
        if decoder is None or not hasattr(decoder, "candidates_for"):
            return None
        return next(
            (message for message in decoder.candidates_for(frame_id, extended)
             if message.name == message_name),
            None,
        )

    @classmethod
    def _j1939_group_identities(cls, extracted, channel_config):
        """
        Identify the J1939 groups asammdf extracted, one per sender.

        asammdf extracts J1939 frames into one group per frame ID and records
        the sender in the group comment (``CAN1 ID=0x18FEF100 CCVS PGN=0xFEF1
        SA=0x0``). Its acquisition source only carries the database ID, and
        its ``acq_name`` prints the SA in decimal behind a ``0x`` prefix, so
        the comment is the reliable record of which frame ID fed the group.

        Returns ``{group_idx: (channel, message_name, frame_id) | None}`` for
        J1939 groups only. ``None`` marks a group the analyzer's own decoder
        would not match: asammdf assigns an undefined sender of a PGN the
        database defines at several source addresses to one of those
        messages, which would put another node's data in its signals. When
        several senders share one message, each gets its own message name.
        """
        identities = {}
        for group_idx, group in enumerate(extracted.groups):
            channel_group = getattr(group, "channel_group", None)
            comment = str(getattr(channel_group, "comment", "") or "")
            match = re.search(
                r"\bID=0x([0-9A-F]+)\b.*\bSA=0x([0-9A-F]+)\b", comment,
                re.IGNORECASE,
            )
            if not match:
                continue
            signal_name = next(
                (
                    decoded_channel.name
                    for decoded_channel in group.channels
                    if getattr(decoded_channel, "channel_type", -1) != 1
                    and decoded_channel.name.lower() not in ("time", "t", "timestamps")
                ),
                None,
            )
            if signal_name is None:
                continue
            channel, message_name, _database_id = cls._decoded_group_metadata(
                extracted, group_idx, signal_name, channel_config
            )
            frame_id = int(match.group(1), 16)
            identity = (channel, message_name, frame_id)
            if channel_config is not None and channel is not None:
                try:
                    decoder = channel_config.decoder_for(*channel)
                except Exception:
                    decoder = None
                if decoder is not None and hasattr(decoder, "candidates_for"):
                    names = {
                        message.name
                        for message in decoder.candidates_for(frame_id, True)
                    }
                    if message_name not in names:
                        identity = None
            identities[group_idx] = identity

        split = multi_sender_messages(
            ((identity[0], identity[1]), identity[2])
            for identity in identities.values() if identity is not None
        )
        for group_idx, identity in identities.items():
            if identity is not None and (identity[0], identity[1]) in split:
                channel, message_name, frame_id = identity
                identities[group_idx] = (
                    channel,
                    source_address_message_name(message_name, frame_id & 0xFF),
                    frame_id,
                )
        return identities

    @staticmethod
    def _decoded_group_metadata(extracted, group_idx, signal_name, channel_config):
        """
        Recover bus/channel/message identity from asammdf group metadata.

        asammdf stamps each extracted group with an acquisition source whose
        path is ``CAN{n}.CAN_DataFrame.ID=0x{id} EXT={bool}`` or
        ``LIN{n}.LIN_Frame.ID=0x{id}``, and gives each signal a display name of
        the form ``{BUS}{n}.{message}.{signal}``.  Both carry the bus, so the
        bus never has to be guessed from the database's file extension — which
        would be wrong anyway, since a DBC legitimately describes a LIN cluster.

        Returns ``((bus, channel) | None, message_name, message_id)``.
        """
        group = extracted.groups[group_idx]
        channel_group = getattr(group, "channel_group", None)
        source = getattr(channel_group, "acq_source", None)
        source_path = str(getattr(source, "path", "") or "")
        acq_name = str(getattr(channel_group, "acq_name", "") or "")
        text = f"{source_path} {acq_name}"

        channel_match = re.search(r"\b(CAN|LIN)(\d+)\b", text, re.IGNORECASE)
        id_match = re.search(r"\bID=0x([0-9A-F]+)", text, re.IGNORECASE)
        channel_key = None
        bus = BusType.CAN
        if channel_match:
            bus = BusType(channel_match.group(1).upper())
            channel_key = (bus, int(channel_match.group(2)))
        message_id = int(id_match.group(1), 16) if id_match else 0

        message_name = ""
        try:
            locations = extracted.channels_db.get(signal_name, ())
            for gi, ci in locations:
                if gi != group_idx:
                    continue
                display_names = getattr(group.channels[ci], "display_names", {}) or {}
                for display_name in display_names:
                    match = re.match(r"(?:CAN|LIN)\d+\.(.+)\.[^.]+$", display_name)
                    if match:
                        message_name = match.group(1)
                        break
                if message_name:
                    break
        except Exception:
            pass

        if not message_name and channel_config is not None and message_id:
            try:
                number = channel_key[1] if channel_key else None
                # An LDF is unreadable by cantools, so building a DBCDecoder
                # for one only raises — and would do so once per signal.
                # asammdf's own display names already named the message in
                # that case; fall through to the synthetic name instead.
                assigned = channel_config.dbc_path_for(bus, number)
                if assigned and Path(assigned).suffix.lower() != ".ldf":
                    decoder = channel_config.decoder_for(bus, number)
                    if decoder is not None:
                        from core.vectorized_decoder import VectorizedDBC
                        candidates = VectorizedDBC(decoder).get_candidates(
                            message_id, is_extended=(message_id > 0x7FF)
                        )
                        if candidates:
                            message_name = candidates[0].name
            except Exception:
                pass

        if not message_name:
            prefix = "LIN_Frame" if bus is BusType.LIN else "CAN_DataFrame"
            message_name = f"{prefix}_{message_id:X}"
        return channel_key, message_name, message_id

    # ── Extended iterator (used by LoadWorker) ────────────────────────────

    def iter_with_frames(self) -> Iterator[tuple[RawFrame, list[DecodedSignalSample]]]:
        """
        Yield (RawFrame, decoded_samples) pairs — identical contract to
        BLFCANReader and ASCCANReader.

        python-can's MF4Reader handles the asammdf call internally.
        ``BusChannel`` is already 1-indexed in the MDF4 bus logging standard
        (unlike BLF/ASC which use 0-indexed and need +1).
        """
        try:
            for msg in self._messages():
                data = bytes(msg.data or b"")
                is_rx = getattr(msg, "is_rx", None)
                direction = (
                    "Rx"      if is_rx is True  else
                    "Tx"      if is_rx is False else
                    "Unknown"
                )

                # MDF bus logging BusChannel is already 1-indexed
                raw_ch = getattr(msg, "channel", None)
                channel = int(raw_ch) if isinstance(raw_ch, (int, float)) else None

                frame = RawFrame(
                    timestamp      = float(msg.timestamp),
                    channel        = channel,
                    arbitration_id = int(msg.arbitration_id),
                    is_extended_id = bool(getattr(msg, "is_extended_id", False)),
                    is_fd          = bool(getattr(msg, "is_fd", False)),
                    dlc            = int(getattr(msg, "dlc", len(data))),
                    data           = data,
                    direction      = direction,
                )
                samples = self.decoder.decode_frame(frame)
                yield frame, samples

        except MDFCANReadError:
            raise
        except Exception as exc:
            raise MDFCANReadError(
                f"Error reading MDF bus log '{self._path}': {exc}"
            ) from exc

    @property
    def decoder(self) -> DBCDecoder:
        if self._decoder is None:
            self._decoder = DBCDecoder(self._dbc_path)
        return self._decoder
