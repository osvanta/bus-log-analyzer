# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Copyright (c) 2025-2026 Dinakaran Ganesan

"""Which error a CAN error frame reports, as each log format records it.

A logger writes an error frame with a code for what the controller saw: a bit
error, a form error, a stuff error and so on. Every format writes that code
its own way; the functions here turn each into one of the kinds below, and
into the direction of the node when the code carries it (0 receiving,
1 sending, 2 not recorded: the RawFrameStore ``directions`` values).

The kind does not fit in a stored frame row, so it travels beside the frames
in an :class:`ErrorKinds` (one entry per error frame, in the order the reader
yields them) and becomes the row's name once the frames are stored: see
``RawFrameStore.name_error_frames``.

Sources of the code tables:

* Vector BLF ``CAN_ERROR_EXT`` and ``CAN_FD_ERROR_64``, and the same codes as
  an ASC line writes them: Vector's BLF object definitions, as the vector_blf
  library documents them.
* SJA1000 error code capture register: the controller's data sheet.
* MDF: the ASAM MDF bus logging enumeration of ``CAN_ErrorFrame.ErrorType``.
* PEAK trace files: PEAK's "PCAN-Trace file format" description.

NOT checked against a log from a real bus: no sample here holds a real error
frame with a code.
"""
from __future__ import annotations

from array import array

# The kinds, as the application names them. 0 is "the log does not say".
UNKNOWN, BIT, FORM, STUFF, CRC, ACK, ACK_DELIMITER, OTHER = range(8)

#: The frame name of an error frame whose kind is not known.
PLAIN_NAME = 'Error frame'

_KIND_WORDS = {
    BIT: 'bit error',
    FORM: 'form error',
    STUFF: 'stuff error',
    CRC: 'CRC error',
    ACK: 'acknowledge error',
    ACK_DELIMITER: 'acknowledge delimiter error',
    OTHER: 'other error',
}

RX, TX, NO_DIRECTION = 0, 1, 2


def frame_name(kind: int) -> str:
    """What the CAN Trace calls an error frame of *kind*."""
    words = _KIND_WORDS.get(kind)
    return f'{PLAIN_NAME}: {words}' if words else PLAIN_NAME


# ── Vector (BLF objects, and the ASC lines written from them) ─────────────

# The Vector CAN core's error codes. 0 to 5 are Vector's published table; 7
# is not in it and is taken from an ASC line a Vector tool wrote, which names
# code 7 "Not Acknowledge error".
_VECTOR_CORE_KINDS = {
    0: BIT, 1: FORM, 2: STUFF, 3: OTHER, 4: CRC, 5: ACK_DELIMITER, 7: ACK,
}
# Its two-bit direction: RX NAK, TX NAK, RX, TX.
_VECTOR_CORE_DIRECTIONS = (RX, TX, RX, TX)
# The SJA1000's two-bit error code.
_SJA1000_KINDS = (BIT, FORM, STUFF, OTHER)

#: ``flags`` bits of an extended error frame: which code is valid.
VECTOR_SJA1000_VALID = 1
VECTOR_CORE_VALID = 2


def from_sja1000(ecc: int) -> tuple[int, int]:
    """Kind and direction from an SJA1000 error code capture register:
    bits 7-6 the error code, bit 5 the direction (1 receiving), bits 4-0 the
    segment of the frame."""
    return _SJA1000_KINDS[(ecc >> 6) & 0x3], RX if ecc & 0x20 else TX


def from_vector_core(code: int) -> tuple[int, int]:
    """Kind and direction from the Vector CAN core's error register: bits
    5-0 the error code, bits 7-6 the direction."""
    return (_VECTOR_CORE_KINDS.get(code & 0x3F, UNKNOWN),
            _VECTOR_CORE_DIRECTIONS[(code >> 6) & 0x3])


def from_vector_flags_ext(flags_ext: int) -> tuple[int, int]:
    """Kind and direction from Vector's extended error flags: bits 11-6 the
    error code, bits 13-12 the direction."""
    return (_VECTOR_CORE_KINDS.get((flags_ext >> 6) & 0x3F, UNKNOWN),
            _VECTOR_CORE_DIRECTIONS[(flags_ext >> 12) & 0x3])


def from_vector(flags: int, ecc: int, flags_ext: int) -> tuple[int, int]:
    """Kind and direction of a Vector extended error frame.

    *flags* says which code the logger filled in: the CAN core's (read from
    *ecc*, and from *flags_ext* if *ecc* names no known kind) or an SJA1000's
    (*ecc*). With neither flag set no code is valid and nothing is claimed.
    """
    if flags & VECTOR_CORE_VALID:
        kind, direction = from_vector_core(ecc)
        if kind == UNKNOWN:
            kind, direction = from_vector_flags_ext(flags_ext)
        return kind, direction
    if flags & VECTOR_SJA1000_VALID:
        return from_sja1000(ecc)
    return UNKNOWN, NO_DIRECTION


def vector_kinds(flags, ecc, flags_ext):
    """:func:`from_vector` for NumPy columns: ``(kinds, directions)``."""
    import numpy as np

    flags = np.asarray(flags).astype(np.uint32)
    ecc = np.asarray(ecc).astype(np.uint32)
    flags_ext = np.asarray(flags_ext).astype(np.uint32)
    core_kinds = np.zeros(64, dtype=np.uint8)
    for code, kind in _VECTOR_CORE_KINDS.items():
        core_kinds[code] = kind
    core_directions = np.array(_VECTOR_CORE_DIRECTIONS, dtype=np.uint8)
    sja_kinds = np.array(_SJA1000_KINDS, dtype=np.uint8)

    core_kind = core_kinds[ecc & 0x3F]
    core_direction = core_directions[(ecc >> 6) & 0x3]
    from_ext = core_kind == UNKNOWN
    core_kind = np.where(from_ext, core_kinds[(flags_ext >> 6) & 0x3F], core_kind)
    core_direction = np.where(
        from_ext, core_directions[(flags_ext >> 12) & 0x3], core_direction)

    core = (flags & VECTOR_CORE_VALID) != 0
    sja = ~core & ((flags & VECTOR_SJA1000_VALID) != 0)
    kinds = np.where(core, core_kind,
                     np.where(sja, sja_kinds[(ecc >> 6) & 0x3], UNKNOWN))
    directions = np.where(
        core, core_direction,
        np.where(sja, np.where((ecc & 0x20) != 0, RX, TX), NO_DIRECTION))
    return kinds.astype(np.uint8), directions.astype(np.uint8)


# ── ASC ───────────────────────────────────────────────────────────────────

# The words a Vector tool writes on a CAN FD error line, most specific first.
_ASC_WORDS = (
    (b'not acknowledge', ACK), (b'ack del', ACK_DELIMITER),
    (b'acknowledge del', ACK_DELIMITER), (b'ack', ACK), (b'stuff', STUFF),
    (b'form', FORM), (b'crc', CRC), (b'bit', BIT), (b'other', OTHER),
)


def _field(tokens: list[bytes], name: bytes) -> int | None:
    """The number after ``name =`` among *tokens*, or None."""
    for index in range(len(tokens) - 2):
        if tokens[index] == name and tokens[index + 1] == b'=':
            try:
                return int(tokens[index + 2], 0)
            except ValueError:
                return None
    return None


def from_asc_line(tokens: list[bytes]) -> tuple[int, int]:
    """Kind and direction from the tokens of an ASC ``ErrorFrame`` line.

    The ways a line is written::

        2.501000 1 ErrorFrame
        2.501010 1 ErrorFrame ECC: 10100010
        2.501020 2 ErrorFrame Flags = 0xe CodeExt = 0x20a2 Code = 0x82 ID = 0 ...
        30.806898 CANFD 5 Tx ErrorFrame Not Acknowledge error, dominant error
            flag fffe c7 31ca Arb. 556 44 0 0 f 64 ...

    ``ECC:`` is an SJA1000 register written bit by bit. ``Flags``, ``Code``
    and ``CodeExt`` are the BLF object's flags, ecc and flagsExt; a CAN FD
    line writes the same three as bare hex numbers before ``Arb.`` or
    ``Data``, after the kind in words.
    """
    try:
        rest = tokens[tokens.index(b'ErrorFrame') + 1:]
    except ValueError:
        return UNKNOWN, NO_DIRECTION
    if not rest:
        return UNKNOWN, NO_DIRECTION
    try:
        if rest[0] == b'ECC:':
            return from_sja1000(int(rest[1], 2))
    except (ValueError, IndexError):
        return UNKNOWN, NO_DIRECTION

    flags, code, code_ext = (_field(rest, b'Flags'), _field(rest, b'Code'),
                             _field(rest, b'CodeExt'))
    if flags is not None and code is not None:
        return from_vector(flags, code, code_ext or 0)

    # A CAN FD line: three hex numbers before the phase word.
    for phase in (b'Arb.', b'Data'):
        if phase in rest:
            at = rest.index(phase)
            if at >= 3:
                try:
                    flags, code, code_ext = (int(token, 16) for token in rest[at - 3:at])
                except ValueError:
                    break
                kind, direction = from_vector(flags, code, code_ext)
                if kind != UNKNOWN:
                    return kind, direction
            break
    words = b' '.join(rest).lower()
    for marker, kind in _ASC_WORDS:
        if marker in words:
            return kind, NO_DIRECTION
    return UNKNOWN, NO_DIRECTION


# ── MDF and PEAK ──────────────────────────────────────────────────────────

# CAN_ErrorFrame.ErrorType: unknown, bit, form, bit stuffing, CRC, acknowledge.
_MDF_KINDS = (UNKNOWN, BIT, FORM, STUFF, CRC, ACK)
# A PEAK error frame's type.
_PEAK_KINDS = {1: BIT, 2: FORM, 4: STUFF, 8: OTHER}


def mdf_kinds(error_types):
    """The kinds of a column of MDF ``CAN_ErrorFrame.ErrorType`` values."""
    import numpy as np

    table = np.zeros(256, dtype=np.uint8)
    table[:len(_MDF_KINDS)] = _MDF_KINDS
    return table[np.minimum(np.asarray(error_types).astype(np.int64), 255) & 0xFF]


def from_peak(error_type: int) -> int:
    """The kind of a PEAK trace file's error frame type."""
    return _PEAK_KINDS.get(error_type, UNKNOWN)


# ── Beside the frames ─────────────────────────────────────────────────────

class ErrorKinds:
    """The kind of every error frame a reader yielded, in the order it
    yielded them: one entry per error frame, whether its kind is known or
    not, so the entries can be matched to the stored rows one to one.

    *times* are on the reader's own time base; only their order and their
    spacing are used.
    """

    __slots__ = ('times', 'kinds')

    def __init__(self) -> None:
        self.times = array('d')
        self.kinds = array('B')

    def __len__(self) -> int:
        return len(self.kinds)

    def add(self, time_s: float, kind: int) -> None:
        self.times.append(time_s)
        self.kinds.append(kind)

    def extend(self, times, kinds) -> None:
        """Add a batch from NumPy columns."""
        import numpy as np

        self.times.frombytes(np.ascontiguousarray(times, dtype=np.float64).tobytes())
        self.kinds.frombytes(np.ascontiguousarray(kinds, dtype=np.uint8).tobytes())
