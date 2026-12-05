# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
Vectorized DBC signal decoder.

The standard cantools `message.decode(payload)` path is pure Python and runs
once per frame. For a 50 MB BLF (~1–2 M frames × ~10 signals) this dominates
load time. This module replaces the per-frame Python work with numpy-vectorised
bit extraction across all frames sharing the same arbitration ID.

Coverage
--------
**Fast path** (vectorised, ≥ 50× faster):
  * little-endian integer signals, signed or unsigned, 1–64 bits
  * big-endian (Motorola sawtooth) integer signals, signed or unsigned,
    1–64 bits, as long as the signal lies within eight consecutive bytes
  * byte-aligned float32 / float64 of either byte order
  * arbitrary `start_bit` (need not be byte-aligned)
  * simple and nested multiplexed branches

**Slow path** (per-row cantools fallback, same speed as the old decoder):
  * a big-endian signal spread over nine bytes (64 bits, not byte-aligned)
  * non-byte-aligned floats
  * multiplexed signals with scaled/nonstandard multiplexer selectors
  * anything that fails the per-message correctness check (compared against
    `message.decode()` on the first row it decodes)

Correctness
-----------
For each cantools message, the vectorized decoder runs once on the first
frame cantools decodes, within the first 32, and compares its output against
`cantools.message.decode()`. If any signal disagrees beyond a tiny
tolerance, the entire message falls back to the per-row cantools decoder for
the rest of the frames in that group.

Undefined multiplexer values
----------------------------
A frame whose multiplexer value the database does not define keeps its
other signals, as asammdf keeps them: the fast path leaves only that
branch's signals out, and the slow path decodes a row cantools rejects with
`core.dbc_decoder.decode_known_branches`. cantools alone would drop the
whole frame.

Short frames
------------
Given each row's byte length, a frame shorter than its message yields only
the signals that fit in the bytes it holds, as `message.decode()` does with
`allow_truncated`: a signal past the end is NaN on that row, never a value
read from the zero padding of the fixed-width record.

Byte order
----------
A DBC gives a Motorola signal's start bit as its most significant bit, in the
sawtooth numbering where bit 7 of byte 0 is followed by bit 0 of byte 1. In
the stream of bits read most significant first, that bit sits at
``(start // 8) * 8 + 7 - start % 8``, and the signal's ``length`` bits follow
it. The fast path assembles the bytes it spans most significant first into
one 64-bit word, shifts and masks, which is what cantools does one row at a
time.

Narrow rows
-----------
Once a message's fast path is verified, :attr:`MessageVectorDecoder.bytes_wanted`
is the number of payload bytes its signals actually read, so a caller can hand
over rows that wide instead of the full 64-byte record. Until then, and for a
message on the slow path, it is the message's length, which cantools needs.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core.dbc_decoder import decode_known_branches

# How many rows the correctness check may look through for one cantools
# decodes: rows with an undefined multiplexer value are skipped.
_VERIFY_ROWS = 32

# ── Single-signal extractor ──────────────────────────────────────────────


class SignalExtractor:
    """Extracts one DBC signal's numeric values from a [N, MAX_BYTES] uint8 array."""

    __slots__ = (
        'name', 'unit', 'choices', 'scale', 'offset',
        'start_bit', 'length', 'byte_order', 'is_signed', 'is_float',
        'fast_path', 'is_multiplexer', 'multiplexer_ids',
        'multiplexer_signal', 'bytes_needed', 'first_byte', 'shift',
    )

    def __init__(self, signal: Any) -> None:
        self.name       = signal.name
        self.unit       = signal.unit or ""
        self.choices    = dict(getattr(signal, 'choices', None) or {})
        self.scale      = float(getattr(signal, 'scale', 1.0) or 1.0)
        self.offset     = float(getattr(signal, 'offset', 0.0) or 0.0)
        self.start_bit  = int(signal.start)
        self.length     = int(signal.length)
        self.byte_order = signal.byte_order   # 'little_endian' | 'big_endian'
        self.is_signed  = bool(signal.is_signed)
        self.is_float   = bool(getattr(signal, 'is_float', False))

        self.is_multiplexer = bool(getattr(signal, 'is_multiplexer', False))
        self.multiplexer_ids = tuple(getattr(signal, 'multiplexer_ids', None) or ())
        self.multiplexer_signal = getattr(signal, 'multiplexer_signal', None)
        # The bytes the signal spans, first_byte to bytes_needed - 1, and for
        # a big-endian signal the right shift that leaves its least
        # significant bit at bit 0 once those bytes are assembled most
        # significant first. bytes_needed is how many bytes a frame must
        # hold for the signal to be in it: only the fast path reads it. The
        # slow path hands cantools the bytes received, and cantools decides.
        big_endian = self.byte_order != 'little_endian'
        if big_endian:
            msb = (self.start_bit // 8) * 8 + 7 - self.start_bit % 8
            lsb = msb + self.length - 1
            self.first_byte = msb // 8
            self.bytes_needed = lsb // 8 + 1
            self.shift = (self.bytes_needed - self.first_byte) * 8 - 1 - (lsb - self.first_byte * 8)
        else:
            self.first_byte = self.start_bit // 8
            self.bytes_needed = (self.start_bit + self.length - 1) // 8 + 1
            self.shift = self.start_bit % 8

        if self.is_float:
            # Only byte-aligned floats of 4 or 8 bytes are fast; a big-endian
            # float's start bit is the top bit of its first byte.
            aligned = (self.start_bit % 8 == 7) if big_endian else (self.start_bit % 8 == 0)
            self.fast_path = aligned and (self.length in (32, 64))
        elif 1 <= self.length <= 64:
            # Assembled in a 64-bit word: a big-endian signal that is not
            # byte-aligned and 64 bits long spans nine bytes and stays slow.
            self.fast_path = self.bytes_needed - self.first_byte <= 8
        else:
            self.fast_path = False

    # ── Fast vectorised extraction ────────────────────────────────────────

    def extract_fast(self, data_arr: np.ndarray) -> np.ndarray:
        if self.is_float:
            return self._extract_float(data_arr)
        return self._extract_int(data_arr)

    def _extract_int(self, data_arr: np.ndarray) -> np.ndarray:
        L        = self.length
        byte_off = self.first_byte
        nbytes   = self.bytes_needed - byte_off
        max_b    = data_arr.shape[1]
        n        = data_arr.shape[0]

        # Assemble the spanned bytes into one uint64: least significant byte
        # first for a little-endian signal, most significant first for a
        # big-endian one. A byte past the row's width reads as zero, as the
        # zero padding of a full-width row would.
        raw = np.zeros(n, dtype=np.uint64)
        if self.byte_order == 'little_endian':
            for i in range(nbytes):
                bidx = byte_off + i
                if bidx >= max_b:
                    break
                raw |= data_arr[:, bidx].astype(np.uint64) << np.uint64(i * 8)
        else:
            for i in range(nbytes):
                bidx = byte_off + i
                raw <<= np.uint64(8)
                if bidx < max_b:
                    raw |= data_arr[:, bidx].astype(np.uint64)

        if self.shift:
            raw = raw >> np.uint64(self.shift)
        if L < 64:
            mask = (np.uint64(1) << np.uint64(L)) - np.uint64(1)
            raw = raw & mask

        if self.is_signed:
            if L == 64:
                result = raw.view(np.int64).astype(np.float64)
            else:
                threshold = np.uint64(1) << np.uint64(L - 1)
                offset_2L = np.int64(1) << np.int64(L)
                signed = raw.astype(np.int64)
                signed = np.where(raw >= threshold, signed - offset_2L, signed)
                result = signed.astype(np.float64)
        else:
            result = raw.astype(np.float64)

        if self.scale != 1.0 or self.offset != 0.0:
            result = result * self.scale + self.offset
        return result

    def _extract_float(self, data_arr: np.ndarray) -> np.ndarray:
        nbytes = self.length // 8
        byte_off = self.first_byte
        slice_arr = data_arr[:, byte_off:byte_off + nbytes]
        if slice_arr.shape[1] < nbytes:
            # Past the row's width: zero bytes, as a full-width row would hold.
            padded = np.zeros((data_arr.shape[0], nbytes), dtype=np.uint8)
            padded[:, :slice_arr.shape[1]] = slice_arr
            slice_arr = padded
        slice_arr = np.ascontiguousarray(slice_arr)
        if self.byte_order == 'little_endian':
            dtype = '<f4' if nbytes == 4 else '<f8'
        else:
            dtype = '>f4' if nbytes == 4 else '>f8'
        floats = slice_arr.view(dtype).reshape(-1).astype(np.float64)
        if self.scale != 1.0 or self.offset != 0.0:
            floats = floats * self.scale + self.offset
        return floats


# ── Per-message decoder (composes signal extractors) ─────────────────────


def _branches_parents_first(extractors: list[SignalExtractor]) -> list[SignalExtractor]:
    """
    The multiplexed signals, each after the multiplexer it depends on.

    cantools lists a message's signals by start bit, so an inner multiplexer
    can come after the signals of its own branches. Matched in that order, a
    branch would take the inner multiplexer's raw bits on a row where the
    outer multiplexer has left it out, and get values cantools never gives.
    """
    by_name = {ext.name: ext for ext in extractors}

    def depth(ext: SignalExtractor) -> int:
        levels, seen = 0, set()
        parent = ext.multiplexer_signal
        while parent in by_name and parent not in seen:
            seen.add(parent)
            levels += 1
            parent = by_name[parent].multiplexer_signal
        return levels

    return sorted(
        (ext for ext in extractors if ext.multiplexer_ids and ext.multiplexer_signal),
        key=depth,
    )


class MessageVectorDecoder:
    """
    Vectorized decoder for one cantools Message.

    Falls back to per-row `message.decode()` for messages that contain any
    non-fast-path signal, OR when the post-build correctness check fails.
    """

    __slots__ = (
        'message', 'signals', 'extractors', 'fully_fast',
        'expected_length', '_decode_kwargs', '_verified', 'branches',
        '_bytes_read',
    )

    def __init__(self, message: Any, decode_kwargs: dict | None = None) -> None:
        self.message     = message
        self.signals     = list(getattr(message, 'signals', []))
        self.extractors  = [SignalExtractor(s) for s in self.signals]
        self.fully_fast  = bool(self.extractors) and all(e.fast_path for e in self.extractors)
        mux_extractors = {e.name: e for e in self.extractors if e.is_multiplexer}
        if any(
            e.multiplexer_ids
            and (
                e.multiplexer_signal not in mux_extractors
                or mux_extractors[e.multiplexer_signal].scale != 1.0
                or mux_extractors[e.multiplexer_signal].offset != 0.0
            )
            for e in self.extractors
        ):
            self.fully_fast = False
        self.expected_length = int(getattr(message, 'length', 8) or 8)
        self._decode_kwargs = decode_kwargs or {
            'decode_choices': False, 'scaling': True,
            'allow_truncated': True, 'allow_excess': True,
        }
        self._verified = False   # per-message correctness check status
        self.branches = _branches_parents_first(self.extractors)
        # The payload bytes the fast path reads: up to the last byte any
        # signal spans, within the message's length.
        self._bytes_read = min(
            self.expected_length,
            max((e.bytes_needed for e in self.extractors), default=0),
        )

    @property
    def bytes_wanted(self) -> int:
        """
        How many payload bytes a row handed to :meth:`decode` must hold.

        The message's length while the slow path may still be taken (before
        the first-row check, or for a message it rejected): cantools reads
        the whole message. Once the fast path is verified, only the bytes the
        signals span, so a caller can skip rebuilding the rest of the record.
        """
        if self.fully_fast and self._verified:
            return self._bytes_read
        return self.expected_length

    # ── Public decode ─────────────────────────────────────────────────────

    def decode(
        self, data_arr: np.ndarray, lengths: np.ndarray | None = None,
    ) -> dict[str, tuple[SignalExtractor, np.ndarray]]:
        """
        Decode every signal across all rows of *data_arr*.

        Parameters
        ----------
        data_arr : np.ndarray  uint8, shape ``(N, MAX_BYTES)`` (≥ expected_length)
        lengths  : np.ndarray  each row's byte length, shape ``(N,)``. A signal
                   that does not fit in a shorter row is NaN there. None reads
                   every row at the message's full length.

        Returns
        -------
        dict mapping signal name → ``(SignalExtractor, numeric_arr float64[N])``
        """
        # Rows that hold the whole message need no lengths: the common case.
        if lengths is not None and (
            len(lengths) == 0 or int(lengths.min()) >= self.expected_length
        ):
            lengths = None
        if self.fully_fast:
            if not self._verified:
                if not self._verify_fast_path(data_arr):
                    self.fully_fast = False
            if self.fully_fast:
                return self._decode_fast(data_arr, lengths)
        return self._decode_slow(data_arr, lengths)

    # ── Fast / slow implementations ──────────────────────────────────────

    def _decode_fast(self, data_arr: np.ndarray,
                     lengths: np.ndarray | None) -> dict[str, tuple]:
        out: dict[str, tuple] = {}
        view = data_arr[:, :self.expected_length]
        for ext in self.extractors:
            values = ext.extract_fast(view)
            if lengths is not None:
                # Past the end of a short frame: padding, not a value. Cut
                # before the multiplexing below, so a cut-off multiplexer
                # leaves every branch out of that row too.
                cut = lengths < ext.bytes_needed
                if cut.any():
                    values[cut] = np.nan
            out[ext.name] = (ext, values)

        # Keep only rows where a multiplexed branch is active.  NaNs are
        # removed by LoadWorker before bulk insertion, producing the same
        # sparse time series as cantools/asammdf instead of one padded series
        # per branch for every message occurrence.  A nested multiplexer is
        # cut before the branches below it are matched against its values.
        for ext in self.branches:
            mux_result = out.get(ext.multiplexer_signal)
            if mux_result is None:
                continue
            values = out[ext.name][1]
            active = np.isin(mux_result[1], ext.multiplexer_ids)
            if not active.all():
                values = values.copy()
                values[~active] = np.nan
                out[ext.name] = (ext, values)
        return out

    def _decode_slow(self, data_arr: np.ndarray,
                     lengths: np.ndarray | None) -> dict[str, tuple]:
        n = data_arr.shape[0]
        per_sig = {ext.name: (ext, np.full(n, np.nan, dtype=np.float64))
                   for ext in self.extractors}
        kwargs = self._decode_kwargs
        msg = self.message
        ex_len = self.expected_length
        for i in range(n):
            # Only the bytes received: cantools leaves out what does not fit.
            size = ex_len if lengths is None else min(ex_len, int(lengths[i]))
            payload = data_arr[i, :size].tobytes()
            try:
                decoded = msg.decode(payload, **kwargs)
            except Exception:
                # A multiplexer value the database does not define: cantools
                # rejects the row, but the signals outside that branch stay.
                try:
                    decoded = decode_known_branches(msg, payload, **kwargs)
                except Exception:
                    continue
            if not isinstance(decoded, dict):
                continue
            for sig_name, (_ext, arr) in per_sig.items():
                if sig_name in decoded:
                    try:
                        arr[i] = float(decoded[sig_name])
                    except (TypeError, ValueError):
                        pass
        return per_sig

    # ── First-row correctness check ──────────────────────────────────────

    def _verify_fast_path(self, data_arr: np.ndarray) -> bool:
        """Compare vectorised output against cantools on the first row it
        decodes, among the first ``_VERIFY_ROWS``."""
        self._verified = True
        if data_arr.shape[0] == 0:
            return True
        # cantools rejects a row whose multiplexer value the database does
        # not define, so there is nothing to check such a row against: a
        # measurement starting on one would otherwise lose the fast path
        # for the whole message.
        for row in range(min(data_arr.shape[0], _VERIFY_ROWS)):
            try:
                payload = data_arr[row, :self.expected_length].tobytes()
                cantools_decoded = self.message.decode(payload, **self._decode_kwargs)
            except Exception:
                continue
            break
        else:
            return False
        if not isinstance(cantools_decoded, dict):
            return False
        view = data_arr[row:row + 1, :self.expected_length]
        for ext in self.extractors:
            try:
                vec_val = float(ext.extract_fast(view)[0])
            except Exception:
                return False
            ref = cantools_decoded.get(ext.name)
            if ref is None:
                # Signal not produced by cantools (e.g. multiplexed off-branch).
                continue
            try:
                ref_val = float(ref)
            except (TypeError, ValueError):
                return False
            if np.isnan(vec_val) and np.isnan(ref_val):
                continue
            if not np.isclose(vec_val, ref_val, rtol=1e-6, atol=1e-9):
                return False
        return True


# ── DBC-level decoder cache ──────────────────────────────────────────────


class VectorizedDBC:
    """
    Wraps an existing `DBCDecoder`, providing vectorised group decode.

    Instances are cheap: the heavy lifting (DBC parse, candidate index) is
    already done by the wrapped DBCDecoder.
    """

    __slots__ = ('dbc', '_msg_decoders')

    def __init__(self, dbc_decoder: Any) -> None:
        self.dbc = dbc_decoder
        self._msg_decoders: dict[int, MessageVectorDecoder] = {}

    def get_message_decoder(self, message: Any) -> MessageVectorDecoder:
        key = id(message)
        dec = self._msg_decoders.get(key)
        if dec is None:
            dec = MessageVectorDecoder(message, self.dbc._get_decode_kwargs())
            self._msg_decoders[key] = dec
        return dec

    def get_candidates(self, arb_id: int, is_extended: bool) -> list[Any]:
        """Same candidates as DBCDecoder, without needing a RawFrame."""
        return self.dbc.candidates_for(arb_id, is_extended)
