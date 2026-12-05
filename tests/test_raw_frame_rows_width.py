# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
RawFrameStore.rows() can return only the first bytes of each frame.

The decode asks a verified message for the bytes its signals span and reads
them from the store, so a classic-CAN group is decoded from the 8-byte words as
they are stored, without putting 64-byte rows back together, and a CAN FD group
gathers only the leading bytes it needs from the overflow file. Whatever the
width, the bytes must be the ones the full rows hold.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.raw_frame_store import FLAG_FD, RawFrameStore


def _store(rows: np.ndarray, flags: np.ndarray) -> RawFrameStore:
    count = len(rows)
    store = RawFrameStore()
    store.append_numpy_batch(
        timestamps=np.arange(count, dtype=np.float64) * 0.001,
        channels=np.ones(count, dtype=np.uint8),
        arb_ids=np.full(count, 0x123, dtype=np.uint32),
        dlcs=np.full(count, rows.shape[1], dtype=np.uint8),
        directions=np.zeros(count, dtype=np.uint8),
        flags=flags,
        data_rows=rows,
    )
    store.seal()
    return store


@pytest.fixture
def mixed_store():
    """Classic frames (8 bytes), FD frames with data past byte 8, and FD
    frames whose bytes past 8 are all zero, which are stored like classic."""
    rng = np.random.default_rng(42)
    rows = np.zeros((40, 64), dtype=np.uint8)
    rows[:, :8] = rng.integers(1, 256, (40, 8), dtype=np.uint8)
    flags = np.zeros(40, dtype=np.uint8)
    for i in range(1, 40, 3):                       # every third: FD with a long payload
        rows[i, 8:8 + 4 * (i % 14 + 1)] = rng.integers(1, 256, 4 * (i % 14 + 1), dtype=np.uint8)
        flags[i] = FLAG_FD
    for i in range(2, 40, 3):                       # FD, but nothing past byte 8
        flags[i] = FLAG_FD
    store = _store(rows, flags)
    try:
        yield store, rows
    finally:
        store.close()


@pytest.mark.parametrize('width', [1, 3, 8, 9, 12, 20, 64])
def test_narrow_rows_are_the_first_bytes_of_the_full_rows(mixed_store, width):
    store, rows = mixed_store
    indices = np.arange(len(rows))

    narrow = store.rows(indices, width)

    assert narrow.shape == (len(rows), width)
    np.testing.assert_array_equal(narrow, rows[:, :width])


def test_a_width_past_64_is_capped(mixed_store):
    store, rows = mixed_store
    assert store.rows(slice(0, 5), 100).shape == (5, 64)


def test_rows_default_to_the_full_record(mixed_store):
    store, rows = mixed_store
    np.testing.assert_array_equal(store.rows(np.arange(len(rows))), rows)


def test_a_selection_of_rows_in_any_order_keeps_each_row_whole(mixed_store):
    store, rows = mixed_store
    indices = np.array([37, 1, 4, 2, 0, 10, 19])

    np.testing.assert_array_equal(store.rows(indices, 12), rows[indices, :12])
    np.testing.assert_array_equal(store.rows(indices, 64), rows[indices])


def test_classic_only_rows_need_no_rebuild():
    rng = np.random.default_rng(7)
    rows = np.zeros((16, 8), dtype=np.uint8)
    rows[:] = rng.integers(0, 256, rows.shape, dtype=np.uint8)
    store = _store(rows, np.zeros(16, dtype=np.uint8))
    try:
        narrow = store.rows(np.arange(16), 8)
        np.testing.assert_array_equal(narrow, rows)
        # No overflowed row, so the bytes come straight from the gathered
        # words: a view, not a fresh zero-filled array.
        assert narrow.base is not None
        np.testing.assert_array_equal(store.rows(np.arange(16), 5), rows[:, :5])
    finally:
        store.close()


def test_the_trace_window_still_sees_whole_frames(mixed_store):
    store, rows = mixed_store
    records = store.get_window([1, 2, 3])
    for record, row in zip(records, rows[1:4]):
        assert record.data == row[:64].tobytes()
