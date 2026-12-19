"""List a GGUF's tensors by type: count and bytes per (type, tensor family). Reads only the header (stdlib only).
Usage: python3 -I gguf_tensor_types.py FILE.gguf"""
import struct, sys
from collections import defaultdict

TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
              12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
              29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
SCALAR_FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

def read_header(path):
    with open(path, "rb") as handle:
        def read(fmt):
            size = struct.calcsize(fmt)
            return struct.unpack("<" + fmt, handle.read(size))
        def read_string():
            (length,) = read("Q")
            return handle.read(length).decode("utf-8", "replace")
        def read_value(value_type):
            if value_type in SCALAR_FORMATS:
                return read(SCALAR_FORMATS[value_type])[0]
            if value_type == 8:
                return read_string()
            if value_type == 9:
                element_type, count = read("I")[0], read("Q")[0]
                values = [read_value(element_type) for _ in range(count)]
                return values if count <= 16 else f"<array of {count}>"
            raise ValueError(f"unknown GGUF value type {value_type}")
        magic, version = handle.read(4), read("I")[0]
        assert magic == b"GGUF", magic
        tensor_count, metadata_count = read("Q")[0], read("Q")[0]
        metadata = {}
        for _ in range(metadata_count):
            key = read_string(); value_type = read("I")[0]
            metadata[key] = read_value(value_type)
        tensors = []
        for _ in range(tensor_count):
            name = read_string(); dimension_count = read("I")[0]
            dimensions = read("Q" * dimension_count)
            tensor_type, offset = read("I")[0], read("Q")[0]
            tensors.append((name, dimensions, tensor_type, offset))
        alignment = metadata.get("general.alignment", 32)
        data_start = (handle.tell() + alignment - 1) // alignment * alignment
        handle.seek(0, 2); file_size = handle.tell()
    return metadata, tensors, data_start, file_size

def family(name):
    parts = name.split(".")
    return ".".join(parts[2:]) if parts[0] == "blk" else name

metadata, tensors, data_start, file_size = read_header(sys.argv[1])
ordered = sorted(tensors, key=lambda tensor: tensor[3])
sizes = {}
for index, (name, _, _, offset) in enumerate(ordered):
    end = ordered[index + 1][3] if index + 1 < len(ordered) else file_size - data_start
    sizes[name] = end - offset
by_type, by_family = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
for name, dimensions, tensor_type, _ in tensors:
    type_name = TYPE_NAMES.get(tensor_type, str(tensor_type))
    by_type[type_name][0] += 1; by_type[type_name][1] += sizes[name]
    key = (type_name, family(name)); by_family[key][0] += 1; by_family[key][1] += sizes[name]
print(f"{sys.argv[1].rsplit('/', 1)[-1]}: {len(tensors)} tensors, arch {metadata.get('general.architecture')}")
for key in ("block_count", "expert_count", "expert_used_count", "embedding_length", "attention.head_count_kv"):
    for metadata_key, value in metadata.items():
        if metadata_key.endswith("." + key):
            print(f"  {metadata_key} = {value}")
print("\nby type:")
for type_name, (count, total) in sorted(by_type.items(), key=lambda item: -item[1][1]):
    print(f"  {type_name:8s} {count:5d} tensors {total / 2**20:10.1f} MiB")
print("\nby type and tensor family (largest 40):")
for (type_name, tensor_family), (count, total) in sorted(by_family.items(), key=lambda item: -item[1][1])[:40]:
    print(f"  {type_name:8s} {tensor_family:40s} {count:4d} x  {total / 2**20:10.1f} MiB")
