# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""A window of records of an MF4 group is read from the blocks that hold it.

Asked for a window (``record_offset``, ``record_count``) of a group of 200 MB
or more, asammdf 8.8.27's ``get`` and ``select`` read and decompress every
data block of the group and keep the window. The readers page through a large
group in windows, so a 5 GB bus log decompressed its group once per window
and took hours to load. ``core.asammdf_fixes`` reads a window from its own
blocks instead, through asammdf's fragment loader; a read of the whole group
keeps asammdf's fast path. The values must be those asammdf's own windowed
read gives: ``get`` leaves out the samples its invalidation bits mark,
``select`` keeps them, and both stay as they were.
"""

from __future__ import annotations

import numpy as np
import pytest

asammdf = pytest.importorskip("asammdf")

import asammdf.mdf as mdf_module  # noqa: E402
from asammdf.blocks import mdf_v4  # noqa: E402

import core.readers  # noqa: E402,F401  (installs the fixes, as every load does)
from core.asammdf_fixes import _original  # noqa: E402

CYCLES = 20_000
GROUP = 0

# asammdf takes its whole-group fast path for a group of 200 MB or more whose
# blocks hold whole records and no invalidation block: 16-byte records, all
# zero, so the file stays small.
BIG_CYCLES = 13_500_000


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """One group in many small compressed blocks: a scaled integer, a float
    with invalidation bits, and a byte array a record, as a bus log's
    DataBytes. Too small for asammdf's fast path: the values' test bed."""
    from asammdf import MDF, Signal

    path = tmp_path_factory.mktemp("windows") / "small.mf4"
    mdf = MDF(version="4.10")
    mdf.configure(write_fragment_size=16 * 1024)
    rng = np.random.default_rng(5)
    t = np.arange(CYCLES, dtype=np.float64) * 0.001 + 1.5
    invalid = (np.arange(CYCLES) % 7) == 3
    signals = [
        Signal(rng.integers(-500, 500, CYCLES).astype(np.int16), t, name="Scaled",
               unit="km/h", conversion={"a": 0.25, "b": -3.0}),
        Signal(rng.normal(size=CYCLES), t, name="Float", invalidation_bits=invalid),
        Signal(rng.integers(0, 256, (CYCLES, 8)).astype(np.uint8), t, name="Payload"),
    ]
    mdf.append(signals, acq_name="Frames")
    mdf.save(path, overwrite=True, compression=2)
    mdf.close()
    with asammdf.MDF(path) as check:
        blocks = len(check.groups[GROUP].data_blocks)
    assert blocks >= 8, f"the test wants many blocks, got {blocks}"
    return path


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """A group large enough for asammdf's fast path, in 4 MB blocks."""
    from asammdf import MDF, Signal

    path = tmp_path_factory.mktemp("windows") / "big.mf4"
    mdf = MDF(version="4.10")
    t = np.zeros(BIG_CYCLES, dtype=np.float64)
    signals = [
        Signal(np.zeros(BIG_CYCLES, dtype=np.uint32), t, name="Counter"),
        Signal(np.zeros(BIG_CYCLES, dtype=np.float32), t, name="Level"),
    ]
    mdf.append(signals, acq_name="Frames")
    mdf.save(path, overwrite=True, compression=2)
    mdf.close()
    with asammdf.MDF(path) as check:
        group = check.groups[GROUP]
        record = group.channel_group.samples_byte_nr + group.channel_group.invalidation_bytes_nr
        blocks = len(group.data_blocks)
    assert record * BIG_CYCLES >= 200 * 1024 * 1024 and blocks >= 40, (record, blocks)
    return path


@pytest.fixture()
def mdf(small):
    with asammdf.MDF(small, process_bus_logging=False) as opened:
        yield opened


@pytest.fixture()
def big_mdf(big):
    with asammdf.MDF(big, process_bus_logging=False) as opened:
        yield opened


class _Count:
    def __init__(self, function):
        self.function = function
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.function(*args, **kwargs)


@pytest.fixture()
def reads(monkeypatch):
    """How a read went: whole-group fast-path calls, and blocks decompressed
    in Python (the fast path decompresses in C and shows no block)."""
    complete = _Count(mdf_v4.get_channel_raw_bytes_complete)
    monkeypatch.setattr(mdf_v4, "get_channel_raw_bytes_complete", complete)
    monkeypatch.setattr(mdf_module, "get_channel_raw_bytes_complete", complete)
    blocks = _Count(lambda: None)
    for block_type, decompress in list(mdf_v4.DECOMPRESS_FUNC_MAP.items()):
        def counted(data, _decompress=decompress):
            blocks.calls += 1
            return _decompress(data)
        monkeypatch.setitem(mdf_v4.DECOMPRESS_FUNC_MAP, block_type, counted)
    return complete, blocks


def _channels(mdf):
    return [
        (channel.name, index)
        for index, channel in enumerate(mdf.groups[GROUP].channels)
        if channel.name != "time"
    ]


def _shipped_get(mdf, **kwargs):
    """asammdf's own get: the whole group read and cut to the window."""
    return _original(mdf_v4.MDF4.get)(mdf._mdf, **kwargs)


def _shipped_select(mdf, *args, **kwargs):
    return _original(asammdf.MDF.select)(mdf, *args, **kwargs)


def _same_signal(got, want):
    np.testing.assert_array_equal(got.samples, want.samples)
    np.testing.assert_array_equal(got.timestamps, want.timestamps)
    if want.invalidation_bits is None:
        assert got.invalidation_bits is None or not len(got.invalidation_bits)
    else:
        np.testing.assert_array_equal(got.invalidation_bits, want.invalidation_bits)
    assert got.unit == want.unit and got.name == want.name
    assert len(got.samples) == len(got.timestamps)


WINDOWS = [
    (0, 100),            # the start
    (9_950, 300),        # across a block boundary
    (CYCLES - 7, 100),   # the end, asked past it
    (CYCLES + 5, 10),    # nothing: past the end
    (5_000, None),       # from there to the end
    (3, 1),              # one record, as the forensics sampler asks
    (7, 0),              # no record
]


# ── The values: asammdf's own, window for window ──────────────────────────

@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("start, count", WINDOWS)
def test_a_window_of_get_gives_what_asammdf_gave(mdf, start, count, raw):
    for _name, index in _channels(mdf):
        asked = dict(group=GROUP, index=index, raw=raw,
                     record_offset=start, record_count=count)
        _same_signal(mdf.get(**asked), _shipped_get(mdf, **asked))


@pytest.mark.parametrize("start, count", WINDOWS)
def test_samples_only_windows_agree_too(mdf, start, count):
    for _name, index in _channels(mdf):
        asked = dict(group=GROUP, index=index, raw=True, samples_only=True,
                     record_offset=start, record_count=count)
        samples, invalid = mdf.get(**asked)
        want_samples, want_invalid = _shipped_get(mdf, **asked)
        np.testing.assert_array_equal(samples, want_samples)
        if want_invalid is None:
            assert invalid is None or not len(invalid)
        else:
            np.testing.assert_array_equal(invalid, want_invalid)


def test_a_window_of_get_cuts_the_whole_read_where_nothing_is_invalid(mdf):
    whole = mdf.get(group=GROUP, index=1, raw=True)
    window = mdf.get(group=GROUP, index=1, raw=True, record_offset=9_950, record_count=300)
    np.testing.assert_array_equal(window.samples, whole.samples[9_950:10_250])
    np.testing.assert_array_equal(window.timestamps, whole.timestamps[9_950:10_250])


@pytest.mark.parametrize("start, count", WINDOWS)
def test_a_window_of_select_gives_what_asammdf_gave(mdf, start, count):
    specs = [(name, GROUP, index) for name, index in _channels(mdf)]
    asked = dict(raw=True, copy_master=False, record_offset=start, record_count=count)
    try:
        want = _shipped_select(mdf, specs, **asked)
    except ValueError:
        # asammdf's general path, the only one for this small group, fails
        # on a window past the end; so it did before.
        with pytest.raises(ValueError):
            mdf.select(specs, **asked)
        return
    got = mdf.select(specs, **asked)
    assert len(got) == len(want) == len(specs)
    for one, other in zip(got, want):
        _same_signal(one, other)


def test_a_window_of_get_master_agrees(mdf):
    whole = mdf.get_master(GROUP)
    np.testing.assert_array_equal(
        mdf.get_master(GROUP, record_offset=9_950, record_count=300),
        whole[9_950:10_250],
    )


def test_a_window_over_several_fragments_is_joined_whole(mdf):
    """The loader hands a window over in fragments and reuses one buffer for
    them: the window must be copied together before the next is asked for."""
    mdf.configure(read_fragment_size=4096)
    for _name, index in _channels(mdf):
        asked = dict(group=GROUP, index=index, raw=True, record_offset=2_500, record_count=6_000)
        _same_signal(mdf.get(**asked), _shipped_get(mdf, **asked))


# ── The cost: only the window's blocks, on a group asammdf would read whole ─

def test_a_window_of_get_reads_only_the_blocks_that_hold_it(big_mdf, reads):
    complete, blocks = reads
    total = len(big_mdf.groups[GROUP].data_blocks)
    signal = big_mdf.get(group=GROUP, index=1, raw=True,
                         record_offset=6_000_000, record_count=1_000)
    assert len(signal.samples) == 1_000
    assert complete.calls == 0, "the window went through the whole-group fast path"
    assert 1 <= blocks.calls <= 2 < total


def test_a_window_of_select_reads_only_the_blocks_that_hold_it(big_mdf, reads):
    complete, blocks = reads
    total = len(big_mdf.groups[GROUP].data_blocks)
    signals = big_mdf.select([("Counter", GROUP, 1), ("Level", GROUP, 2)], raw=True,
                             copy_master=False, record_offset=6_000_000, record_count=1_000)
    assert [len(signal.samples) for signal in signals] == [1_000, 1_000]
    assert complete.calls == 0, "the window went through the whole-group fast path"
    assert 1 <= blocks.calls <= 2 < total


def test_a_pass_in_windows_decompresses_each_block_about_once(big_mdf, reads):
    _complete, blocks = reads
    total = len(big_mdf.groups[GROUP].data_blocks)
    step = 1 << 20
    for start in range(0, BIG_CYCLES, step):
        big_mdf.get(group=GROUP, index=1, raw=True, record_offset=start, record_count=step)
    # A window that straddles a boundary decompresses that block twice;
    # never the whole group per window.
    assert total <= blocks.calls <= total + BIG_CYCLES // step + 1


def test_a_whole_read_keeps_the_fast_path(big_mdf, reads):
    complete, blocks = reads
    big_mdf.get(group=GROUP, index=1, raw=True)
    big_mdf.select([("Counter", GROUP, 1)], raw=True)
    assert complete.calls == 2 and blocks.calls == 0


def test_a_window_past_the_end_stays_with_asammdf(big_mdf, reads):
    """asammdf's general path fails on a window past the end; its own select
    gives empty signals there, at the price of the whole read."""
    signals = big_mdf.select([("Counter", GROUP, 1)], raw=True,
                             record_offset=BIG_CYCLES + 5, record_count=10)
    assert len(signals[0].samples) == 0
    assert reads[0].calls == 1


def test_without_the_fix_a_window_reads_the_whole_group(big_mdf, reads):
    """asammdf as shipped: the reason for the fix. When this fails, asammdf
    reads windows from their blocks itself and the fix can go."""
    complete, _blocks = reads
    _shipped_get(big_mdf, group=GROUP, index=1, raw=True,
                 record_offset=6_000_000, record_count=1_000)
    _shipped_select(big_mdf, [("Counter", GROUP, 1)], raw=True,
                    record_offset=6_000_000, record_count=1_000)
    assert complete.calls == 2
