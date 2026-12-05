# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""
Big-endian (Motorola) signals take the vectorised fast path and give exactly
what cantools gives row by row. Before, one Motorola signal sent its whole
message to the per-row slow path: in a three-channel stress log with 19 such
messages that was 13 % of the frames and half of the decode time.

Also the narrow rows a verified decoder asks for: `bytes_wanted` is the
message's length until the first-row check has passed, and the bytes the
signals span after it, so a caller never hands cantools a cut-off row.
"""
from __future__ import annotations

import cantools
import numpy as np
import pytest

from core.vectorized_decoder import MessageVectorDecoder, SignalExtractor

_KWARGS = {'decode_choices': False, 'scaling': True,
           'allow_truncated': True, 'allow_excess': True}

# Every big-endian layout the fast path claims: unsigned and signed, within one
# byte, across byte boundaries, one bit, byte-aligned 32 and 64 bits, scaled,
# a multiplexer, floats of both sizes; and the one it does not: 64 bits that
# are not byte-aligned, which span nine bytes.
_DBC = '''VERSION ""
NS_ :
BS_:
BU_: ECU
BO_ 256 Motorola: 8 ECU
 SG_ U16 : 7|16@0+ (1,0) [0|65535] "" ECU
 SG_ S12 : 39|12@0- (0.25,-10) [0|0] "" ECU
 SG_ U9 : 23|9@0+ (1,0) [0|511] "" ECU
 SG_ Bit : 30|1@0+ (1,0) [0|1] "" ECU
BO_ 257 Aligned: 8 ECU
 SG_ U32 : 7|32@0+ (0.001,-5) [0|0] "" ECU
 SG_ S32 : 39|32@0- (1,0) [0|0] "" ECU
BO_ 258 Wide: 8 ECU
 SG_ U64 : 7|64@0+ (1,0) [0|0] "" ECU
BO_ 259 Odd: 16 ECU
 SG_ Spans9 : 6|64@0+ (1,0) [0|0] "" ECU
 SG_ After : 103|8@1+ (1,0) [0|255] "" ECU
BO_ 260 Floats: 12 ECU
 SG_ F32 : 7|32@0- (1,0) [0|0] "" ECU
 SG_ F64 : 39|64@0- (1,0) [0|0] "" ECU
BO_ 261 Muxed: 8 ECU
 SG_ Sel M : 7|8@0+ (1,0) [0|255] "" ECU
 SG_ A m1 : 15|16@0+ (1,0) [0|65535] "" ECU
 SG_ B m2 : 23|8@0- (1,0) [0|0] "" ECU
BO_ 262 Mixed: 8 ECU
 SG_ Intel : 0|12@1+ (1,0) [0|4095] "" ECU
 SG_ Moto : 23|12@0+ (1,0) [0|4095] "" ECU
 SG_ Late : 48|16@1+ (1,0) [0|65535] "" ECU
SIG_VALTYPE_ 260 F32 : 1;
SIG_VALTYPE_ 260 F64 : 2;
'''


@pytest.fixture(scope='module')
def db():
    return cantools.database.load_string(_DBC, database_format='dbc')


def _rows(message, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = np.zeros((count, 64), dtype=np.uint8)
    rows[:, :message.length] = rng.integers(0, 256, (count, message.length), dtype=np.uint8)
    if message.name == 'Muxed':
        # Only the multiplexer values the message defines: cantools refuses others.
        rows[:, 0] = rng.choice([1, 2], size=count)
    if message.name == 'Floats':
        # Real numbers, not random bit patterns: no NaN or infinity to compare.
        rows[:, 0:4] = rng.normal(size=count).astype('>f4').view(np.uint8).reshape(count, 4)
        rows[:, 4:12] = (rng.normal(size=count) * 1e6).astype('>f8').view(np.uint8).reshape(count, 8)
    return rows


def _cantools(message, rows: np.ndarray, name: str) -> np.ndarray:
    out = np.full(len(rows), np.nan)
    for i, row in enumerate(rows):
        decoded = message.decode(row[:message.length].tobytes(), **_KWARGS)
        if name in decoded:
            out[i] = float(decoded[name])
    return out


@pytest.mark.parametrize('name', ['Motorola', 'Aligned', 'Wide', 'Floats', 'Muxed', 'Mixed'])
def test_big_endian_messages_are_fast_and_match_cantools(db, name):
    message = db.get_message_by_name(name)
    decoder = MessageVectorDecoder(message, _KWARGS)
    rows = _rows(message, 400, seed=sum(map(ord, name)))

    result = decoder.decode(rows)

    assert decoder.fully_fast is True, 'a Motorola signal must not force the slow path'
    for signal in message.signals:
        expected = _cantools(message, rows, signal.name)
        np.testing.assert_allclose(result[signal.name][1], expected, rtol=1e-9, atol=1e-9,
                                   equal_nan=True, err_msg=f'{name}.{signal.name}')


def test_the_signed_range_is_the_whole_two_complement_range(db):
    message = db.get_message_by_name('Motorola')
    decoder = MessageVectorDecoder(message, _KWARGS)
    # S12 occupies bits 39..28 in sawtooth numbering: byte 4 and the top
    # nibble of byte 5. 0x800 is the most negative raw value, 0x7FF the
    # largest, 0xFFF is -1.
    rows = np.zeros((3, 8), dtype=np.uint8)
    rows[0, 4], rows[0, 5] = 0x80, 0x00
    rows[1, 4], rows[1, 5] = 0x7F, 0xF0
    rows[2, 4], rows[2, 5] = 0xFF, 0xF0

    values = decoder.decode(rows)['S12'][1]

    np.testing.assert_allclose(values, [-2048 * 0.25 - 10, 2047 * 0.25 - 10, -1 * 0.25 - 10])


def test_a_signal_over_nine_bytes_stays_on_the_slow_path_and_still_decodes(db):
    message = db.get_message_by_name('Odd')
    decoder = MessageVectorDecoder(message, _KWARGS)
    rows = _rows(message, 50, seed=9)

    result = decoder.decode(rows)

    assert decoder.fully_fast is False
    for signal in message.signals:
        np.testing.assert_allclose(result[signal.name][1], _cantools(message, rows, signal.name))


def test_bytes_needed_is_the_last_byte_a_motorola_signal_touches(db):
    message = db.get_message_by_name('Motorola')
    by_name = {e.name: e for e in (SignalExtractor(s) for s in message.signals)}
    # U16: bytes 0 and 1 -> two bytes. U9: from byte 2 bit 7 into byte 3 ->
    # four. Bit: byte 3 bit 6 -> four. S12: byte 4 and the top of byte 5 ->
    # six. Spans9 (Odd): from byte 0 bit 6, 64 bits, ends in byte 8 -> nine.
    assert by_name['U16'].bytes_needed == 2
    assert by_name['U9'].bytes_needed == 4
    assert by_name['Bit'].bytes_needed == 4
    assert by_name['S12'].bytes_needed == 6
    odd = db.get_message_by_name('Odd')
    assert SignalExtractor(odd.signals[0]).bytes_needed == 9
    assert SignalExtractor(odd.signals[0]).fast_path is False


def test_a_short_frame_gives_no_value_for_a_motorola_signal_past_its_end(db):
    message = db.get_message_by_name('Motorola')
    decoder = MessageVectorDecoder(message, _KWARGS)
    rows = _rows(message, 6, seed=3)
    lengths = np.array([8, 8, 1, 2, 5, 6], dtype=np.uint8)
    for i, length in enumerate(lengths):
        rows[i, length:] = 0

    result = decoder.decode(rows, lengths=lengths)

    for signal in message.signals:
        expected = np.array([
            _cantools(message, rows[i:i + 1, :length], signal.name)[0]
            if length >= 1 else np.nan
            for i, length in enumerate(lengths)
        ])
        np.testing.assert_allclose(result[signal.name][1], expected, equal_nan=True,
                                   err_msg=signal.name)


def test_bytes_wanted_is_the_message_length_until_the_fast_path_is_verified(db):
    # Before the first-row check the slow path is still possible, and cantools
    # needs the whole message: eight bytes, although Muxed's signals end in
    # byte 2 and Motorola's in byte 5.
    for name, after in (('Muxed', 3), ('Motorola', 6), ('Mixed', 8)):
        message = db.get_message_by_name(name)
        decoder = MessageVectorDecoder(message, _KWARGS)
        assert decoder.bytes_wanted == 8, name

        decoder.decode(_rows(message, 4, seed=1))

        assert decoder.fully_fast, name
        assert decoder.bytes_wanted == after, name


def test_bytes_wanted_stays_the_message_length_on_the_slow_path(db):
    message = db.get_message_by_name('Odd')
    decoder = MessageVectorDecoder(message, _KWARGS)
    decoder.decode(_rows(message, 4, seed=7))
    assert decoder.fully_fast is False
    assert decoder.bytes_wanted == 16


def test_rows_as_narrow_as_bytes_wanted_decode_like_full_rows(db):
    message = db.get_message_by_name('Muxed')
    decoder = MessageVectorDecoder(message, _KWARGS)
    rows = _rows(message, 300, seed=11)
    full = decoder.decode(rows)

    narrow = decoder.decode(np.ascontiguousarray(rows[:, :decoder.bytes_wanted]))

    for name, (_ext, values) in full.items():
        np.testing.assert_allclose(narrow[name][1], values, equal_nan=True)


def test_rows_narrower_than_a_signal_read_as_zero_padding(db):
    # A caller that hands over fewer bytes than a signal spans gets the value
    # of the zero padding, never an exception: the same as a full-width row
    # whose frame was shorter.
    message = db.get_message_by_name('Aligned')
    decoder = MessageVectorDecoder(message, _KWARGS)
    rows = _rows(message, 5, seed=13)
    decoder.decode(rows)                       # verify on full rows first

    cut = decoder.decode(np.ascontiguousarray(rows[:, :6]))

    padded = rows.copy()
    padded[:, 6:] = 0
    expected = decoder.decode(padded)
    for name in ('U32', 'S32'):
        np.testing.assert_allclose(cut[name][1], expected[name][1])
