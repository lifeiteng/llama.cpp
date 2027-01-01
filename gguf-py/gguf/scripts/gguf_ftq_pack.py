"""Pack Qwen3 FTQ attention weights into one QKV tensor per layer.

Run from gguf-py with python -m gguf.scripts.gguf_ftq_pack INPUT.gguf OUTPUT.gguf.
Requires fixed-rate 128-aligned matrices with matching formats and input rotations.
Existing output files are never replaced. Adapters targeting separate Q/K/V weights
are not remapped. The GPU reduction order can change after packing.
"""

import argparse
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

import gguf


def pack_rows(tensors: list[gguf.ReaderTensor]) -> np.ndarray:
    """Concatenate aligned FTQ1 tile rows, retaining a single input sign vector."""
    if len(tensors) != 3:
        raise ValueError("Expected Q, K and V")
    header = bytearray(tensors[0].data[:64])
    payloads, scales, signs = [], [], []
    rows = 0
    common = None
    for tensor in tensors:
        data = tensor.data
        if tensor.tensor_type != gguf.GGMLQuantizationType.FTQ or len(tensor.shape) != 2:
            raise ValueError(f"{tensor.name} must be a dense FTQ matrix")
        if len(data) < 64 or bytes(data[:16]) != struct.pack("<4sIII", b"FTQ1", 1, 32, 1):
            raise ValueError(f"Invalid FTQ1 header in {tensor.name}")
        n, k, flags, rate, lut, scale = struct.unpack_from("<IIIHBB", data, 16)
        pb, sb, crc, ext = struct.unpack_from("<QQII", data, 40)
        if (tuple(tensor.shape) != (k, n) or not k or not n or k % 128 or n % 128 or
                flags != 3 or ext or lut not in (0, 2) or scale != 0 or not 8 <= rate <= 64 or
                pb != n * k * rate // 64 or sb != 2 * n or len(data) != 64 + pb + sb + (k + n) // 8):
            raise ValueError(f"Unsupported layout or size in {tensor.name}")
        if zlib.crc32(data[60:], zlib.crc32(bytes(4), zlib.crc32(data[:56]))) != crc:
            raise ValueError(f"CRC mismatch in {tensor.name}")
        if bytes(data[20:40]) != header[20:40]:
            raise ValueError(f"Incompatible FTQ format in {tensor.name}")
        end = 64 + pb + sb
        incoming = data[end:end + k // 8]
        if common is not None and not np.array_equal(incoming, common):
            raise ValueError(f"Different input rotation in {tensor.name}")
        common = incoming
        rows += n
        payloads.append(data[64:64 + pb])
        scales.append(data[64 + pb:end])
        signs.append(data[end + k // 8:])
    if rows > 0xffffffff or common is None:
        raise ValueError("Invalid packed row count")
    struct.pack_into("<I", header, 16, rows)
    struct.pack_into("<QQI", header, 40, sum(map(len, payloads)), sum(map(len, scales)), 0)
    result = np.concatenate([np.frombuffer(header, dtype=np.uint8), *payloads, *scales, common, *signs])
    struct.pack_into("<I", result, 56, zlib.crc32(result))
    return result


def convert(source: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(target)
    reader = gguf.GGUFReader(source)
    if (sys.byteorder != "little" or reader.endianess != gguf.GGUFEndian.LITTLE or
            reader.fields[gguf.Keys.General.ARCHITECTURE].contents() != "qwen3" or
            any(key.startswith("split.") for key in reader.fields)):
        raise ValueError("Expected a single little-endian Qwen3 GGUF")
    tensors = {t.name: t for t in reader.tensors}
    fields = reader.fields
    width = fields["qwen3.embedding_length"].contents()
    heads = fields["qwen3.attention.head_count"].contents()
    kv_heads = fields["qwen3.attention.head_count_kv"].contents() if "qwen3.attention.head_count_kv" in fields else heads
    if not isinstance(heads, int) or not isinstance(kv_heads, int) or heads <= 0 or kv_heads <= 0 or heads % kv_heads:
        raise ValueError("Expected uniform Qwen3 attention head counts")
    key_len = fields.get("qwen3.attention.key_length")
    value_len = fields.get("qwen3.attention.value_length")
    dk = key_len.contents() if key_len else width // heads
    dv = value_len.contents() if value_len else dk
    expected = (heads * dk, kv_heads * dk, kv_heads * dv)
    groups = {}
    skip = set()
    for layer in range(reader.fields["qwen3.block_count"].contents()):
        prefix = f"blk.{layer}."
        names = [prefix + f"attn_{role}.weight" for role in "qkv"]
        dst = prefix + "attn_qkv.weight"
        if dst in tensors or any(name not in tensors for name in names):
            raise ValueError(f"Expected separate Q/K/V weights for layer {layer}")
        if any(tuple(tensors[name].shape) != (width, n) for name, n in zip(names, expected)):
            raise ValueError(f"Projection dimensions do not match attention metadata in layer {layer}")
        side = tuple(name.removesuffix("weight") for name in [*names, dst])
        if any(key.startswith(side) and key not in names for key in tensors):
            raise ValueError(f"Unsupported projection side tensors in layer {layer}")
        groups[names[0]] = (dst, names)
        skip.update(names[1:])
    if not groups:
        raise ValueError("No projections to pack")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "packed.gguf"
        writer = gguf.GGUFWriter(path, "qwen3")
        writer.data_alignment = reader.alignment
        for key, field in reader.fields.items():
            if key == gguf.Keys.General.ARCHITECTURE or key.startswith("GGUF."):
                continue
            kind = field.types[0]
            subtype = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(key, field.contents(), kind, sub_type=subtype)
        for name, tensor in tensors.items():
            if name in skip:
                continue
            if name in groups:
                dst, names = groups[name]
                parts = [tensors[n] for n in names]
                packed = pack_rows(parts)
                shape = (sum(int(t.shape[1]) for t in parts), int(tensor.shape[0]))
                writer.add_tensor(dst, packed, raw_shape=shape, raw_dtype=tensor.tensor_type)
            else:
                raw = tuple(reversed(tensor.shape.tolist())) if tensor.tensor_type == gguf.GGMLQuantizationType.FTQ else None
                writer.add_tensor(name, tensor.data, raw_shape=raw, raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        target.hardlink_to(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
