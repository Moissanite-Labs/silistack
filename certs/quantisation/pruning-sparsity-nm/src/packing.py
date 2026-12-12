"""Canonical low-index-first N:M metadata for exact, already masked rows."""

from fractions import Fraction
from typing import NamedTuple

FORMATS = ((1, 4), (2, 4), (4, 8))


def _width(n, m):
    if type(n) is not int or type(m) is not int or (n, m) not in FORMATS:
        raise ValueError("unsupported N:M shape")
    return (m - 1).bit_length()


def encode(indices, n, m):
    """Bit i*width starts the i-th retained index, in ascending order."""
    width = _width(n, m)
    if len(indices) != n:
        raise ValueError("wrong population")
    previous, code = -1, 0
    for position, index in enumerate(indices):
        if type(index) is not int or not previous < index < m:
            raise ValueError("indices must increase strictly within the group")
        code |= index << (position * width)
        previous = index
    return code


def decode(code, n, m):
    width = _width(n, m)
    if type(code) is not int or not 0 <= code < (1 << (n * width)):
        raise ValueError("metadata does not fit the field")
    indices = tuple((code >> (position * width)) & (m - 1) for position in range(n))
    if any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError("noncanonical metadata")
    return indices


class PackedRow(NamedTuple):
    metadata: bytes
    values: tuple


def _check_values(values):
    if not all(type(x) in (int, Fraction) for x in values):
        raise ValueError("expected integer or rational values")


def pack(row, masks, n, m):
    """Require zeros outside the retained slots. Retained zeros are legal."""
    bits = n * _width(n, m)
    groups = len(masks)
    if not groups or len(row) != groups * m:
        raise ValueError("inconsistent row and mask dimensions")
    _check_values(row)
    metadata, values = bytearray(), []
    pending = filled = 0
    for g, indices in enumerate(masks):
        pending |= encode(indices, n, m) << filled
        filled += bits
        while filled >= 8:
            metadata.append(pending & 255)
            pending >>= 8
            filled -= 8
        group = row[g * m:(g + 1) * m]
        if any(x != 0 and j not in indices for j, x in enumerate(group)):
            raise ValueError("nonzero outside mask")
        values.extend(group[j] for j in indices)
    if filled:
        metadata.append(pending)
    return PackedRow(bytes(metadata), tuple(values))


def unpack(packed, n, m):
    """Return the exact row and its explicit support, checking all padding."""
    bits = n * _width(n, m)
    metadata, values = packed
    _check_values(values)
    groups, tail = divmod(len(values), n)
    if type(metadata) is not bytes or not groups or tail or len(metadata) != (bits * groups + 7) // 8:
        raise ValueError("invalid payload lengths or metadata type")
    source = iter(metadata)
    pending = filled = 0
    row, masks = [0] * (groups * m), []
    for g in range(groups):
        while filled < bits:
            pending |= next(source) << filled
            filled += 8
        indices = decode(pending & ((1 << bits) - 1), n, m)
        pending >>= bits
        filled -= bits
        masks.append(indices)
        for j, index in enumerate(indices):
            row[m * g + index] = values[n * g + j]
    if pending:
        raise ValueError("nonzero row padding")
    return tuple(row), tuple(masks)


def savings(n, m, value_bits, groups):
    """Return the payload-only and byte-padded total fractions saved per row."""
    bits = n * _width(n, m)
    if any(type(x) is not int or x <= 0 for x in (value_bits, groups)):
        raise ValueError("positive bit width and group count required")
    index_bits = 8 * ((bits * groups + 7) // 8)
    payload = Fraction(m - n, m)
    return payload, payload - Fraction(index_bits, m * groups * value_bits)
