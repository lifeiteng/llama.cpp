import struct
import numpy as np
import pytest

from gguf.gguf_reader import GGUFReader


def _write_gguf(path, n_dims_field, dims, offset=0):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)  # version 3, 1 tensor, 0 kv
    name = b'bad_tensor'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', n_dims_field)
    for d in dims:
        buf += struct.pack('<Q', d)
    buf += struct.pack('<I', 0)  # dtype F32
    buf += struct.pack('<Q', offset)  # tensor offset
    buf += b'\x00' * 64
    path.write_bytes(buf)


def test_n_dims_upper_bound(tmp_path):
    # crafted file claims 1_000_000 dims; must be rejected, not read past EOF
    p = tmp_path / 'evil_ndims.gguf'
    _write_gguf(p, 1_000_000, [1] * 8)
    with pytest.raises(ValueError, match='exceeds GGML_MAX_DIMS'):
        GGUFReader(p)


def test_dims_product_no_uint64_wraparound(tmp_path):
    # dims whose true product overflows uint64; np.prod would wrap to 4 and
    # silently pass an undersized read. The reader must not accept it.
    dims = [4194305, 4194305, 211106198978564]
    assert int(np.prod(np.array(dims, dtype=np.uint64))) == 4  # the wrap bug
    p = tmp_path / 'evil_overflow.gguf'
    _write_gguf(p, len(dims), dims)
    with pytest.raises(ValueError):
        GGUFReader(p)


def test_tensor_offset_no_uint64_wraparound(tmp_path):
    # offset 2**64 - 1 must be rejected, not wrap around
    p = tmp_path / 'evil_offset.gguf'
    _write_gguf(p, 1, [4], offset=2**64 - 1)
    with pytest.raises(ValueError, match='exceeds file size'):
        GGUFReader(p)


def _make_ftq1_blob(rows, cols, flags=0, rate_q3=20, lut_kind=4, lut_id=5,
                    payload_bytes=320, scales_bytes=64, lut_bytes=0, extra_sections=()):
    has_lut = 1 if lut_bytes > 0 else 0
    hdr = bytearray(64)
    hdr[0:4] = b'FTQ1'
    struct.pack_into('<III', hdr, 4, 1, 64, 0)
    struct.pack_into('<IIIHBBHH', hdr, 16, rows, cols, flags, rate_q3, lut_kind, 0, lut_id, 1)
    struct.pack_into('<QQII', hdr, 40, payload_bytes, scales_bytes, 0, has_lut)

    def _align16(n):
        return (n + 15) & ~15

    total = 64 + _align16(payload_bytes) + _align16(scales_bytes)
    if has_lut:
        total += _align16(lut_bytes)
    for sec_len in extra_sections:
        total += _align16(sec_len)
    blob = bytearray(total)
    blob[:64] = hdr
    return bytes(blob)


def _write_ftq_gguf(path, dims, blob):
    buf = bytearray(b'GGUF' + struct.pack('<IQQ', 3, 1, 0))
    name = b'ftq_w'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', len(dims))
    for d in dims:
        buf += struct.pack('<Q', d)
    buf += struct.pack('<I', 202)  # GGMLQuantizationType.FTQ
    buf += struct.pack('<Q', 0)
    pad = (-len(buf)) % 32
    buf += b'\x00' * pad
    buf += blob
    path.write_bytes(bytes(buf))


def test_ftq_e2m1_1024_reader_support(tmp_path):
    # Built-in FTQ_LUT_E2M1_1024 (lut_kind=4, lut_id=5, has_lut=0)
    b_builtin = _make_ftq1_blob(32, 64, flags=0, rate_q3=20, lut_kind=4, lut_id=5,
                                payload_bytes=320, scales_bytes=64, lut_bytes=0)
    p_builtin = tmp_path / 'ftq_e2m1_builtin.gguf'
    _write_ftq_gguf(p_builtin, [64, 32], b_builtin)
    r_builtin = GGUFReader(p_builtin)
    assert len(r_builtin.tensors) == 1
    assert r_builtin.tensors[0].n_bytes == len(b_builtin)

    # Custom 1024-byte FTQ_LUT_E2M1_1024 (lut_kind=4, flags=FTQ_FLAG_CUSTOM_LUT=8, has_lut=1)
    # on a 3D MoE tensor (2 experts)
    b_custom = _make_ftq1_blob(32, 64, flags=8, rate_q3=20, lut_kind=4, lut_id=0,
                               payload_bytes=320, scales_bytes=64, lut_bytes=1024)
    p_custom = tmp_path / 'ftq_e2m1_custom_moe.gguf'
    _write_ftq_gguf(p_custom, [64, 32, 2], b_custom * 2)
    r_custom = GGUFReader(p_custom)
    assert len(r_custom.tensors) == 1
    assert r_custom.tensors[0].n_bytes == len(b_custom) * 2

    # ROW_TILE + CUSTOM_LUT with non-16-multiple rows (rows=7, cols=128, flags=16|8=24)
    b_row_tile = _make_ftq1_blob(7, 128, flags=24, rate_q3=20, lut_kind=4, lut_id=0,
                                 payload_bytes=7 * 4 * 40, scales_bytes=7 * 2, lut_bytes=1024)
    p_row_tile = tmp_path / 'ftq_e2m1_row_tile.gguf'
    _write_ftq_gguf(p_row_tile, [128, 7], b_row_tile)
    r_row_tile = GGUFReader(p_row_tile)
    assert r_row_tile.tensors[0].n_bytes == len(b_row_tile)


def test_ftq_unknown_lut_kind_rejected(tmp_path):
    b_bad = _make_ftq1_blob(32, 64, flags=8, rate_q3=20, lut_kind=5, lut_id=0,
                            payload_bytes=320, scales_bytes=64, lut_bytes=1024)
    p_bad = tmp_path / 'ftq_bad_lut_kind.gguf'
    _write_ftq_gguf(p_bad, [64, 32], b_bad)
    with pytest.raises(ValueError, match='unknown lut_kind 5'):
        GGUFReader(p_bad)
