import struct
import zlib

import numpy as np
import pytest

import gguf
from gguf.scripts.gguf_ftq_pack import convert


def blob(rows, rate, marker, sign):
    header = struct.pack("<4sIIIIIIHBBfHHQQII", b"FTQ1", 1, 32, 1, rows, 128, 3,
                         rate, 0, 0, 0.5, 1, 1, rows * 2 * rate, 2 * rows, 0, 0)
    data = bytearray(header + bytes([marker]) * (rows * 2 * rate) +
                     bytes([marker + 4]) * (2 * rows) + bytes([sign]) * 16 +
                     bytes([marker + 8]) * (rows // 8))
    struct.pack_into("<I", data, 56, zlib.crc32(data))
    return np.frombuffer(data, dtype=np.uint8)


def fixture(path, rate, bad=None):
    w = gguf.GGUFWriter(path, "qwen3")
    w.add_block_count(1)
    w.add_embedding_length(128)
    w.add_head_count(2)
    w.add_head_count_kv(1)
    w.add_key_length(64 if bad == "dimensions" else 128)
    w.add_value_length(128)
    w.add_custom_alignment(64)
    w.add_token_list(["hello", "world"])
    for i, (name, rows) in enumerate([("q", 256), ("k", 128), ("v", 128)]):
        data = blob(rows, rate + int(bad == "format" and i == 1), i, 1 if bad == "rotation" and i == 2 else 0)
        if bad == "crc" and i == 2:
            data[64] ^= 1
        w.add_tensor(f"blk.0.attn_{name}.weight", data, raw_shape=(rows, 128), raw_dtype=gguf.GGMLQuantizationType.FTQ)
    if bad == "bias":
        w.add_tensor("blk.0.attn_q.bias", np.zeros(256, np.float32))
    w.add_tensor("output_norm.weight", np.arange(128, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.mark.parametrize("rate", range(8, 65))
def test_pack(tmp_path, rate):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    fixture(src, rate)
    convert(src, dst)
    reader = gguf.GGUFReader(dst)
    assert reader.alignment == 64
    assert reader.fields["tokenizer.ggml.tokens"].contents() == ["hello", "world"]
    qkv, norm = reader.tensors
    assert qkv.name == "blk.0.attn_qkv.weight"
    assert list(qkv.shape) == [128, 512]
    expected = bytearray(blob(512, rate, 0, 0))
    def section(offset, size):
        return b"".join(bytes([i + offset]) * (n * size) for i, n in enumerate([256, 128, 128]))

    expected[64:] = (section(0, 2 * rate) + section(4, 2) + bytes(16) +
                     bytes([8]) * 32 + bytes([9]) * 16 + bytes([10]) * 16)
    struct.pack_into("<I", expected, 56, 0)
    struct.pack_into("<I", expected, 56, zlib.crc32(expected))
    assert bytes(qkv.data) == expected
    np.testing.assert_array_equal(norm.data, np.arange(128, dtype=np.float32))
    with pytest.raises(FileExistsError):
        convert(src, dst)


@pytest.mark.parametrize("bad", ["format", "crc", "rotation", "bias", "dimensions"])
def test_incompatible(tmp_path, bad):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    fixture(src, 24, bad)
    with pytest.raises(ValueError):
        convert(src, dst)
    assert not dst.exists()
