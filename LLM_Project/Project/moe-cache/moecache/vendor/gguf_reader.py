"""Minimal GGUF reader (header + tensor infos + memmap), no external deps."""

import struct

import numpy as np

GGML_TYPES = {  # type_id: (name, block_size, bytes_per_block)
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    30: ("BF16", 1, 2),
}
_VT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Buf:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def str(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def val(self, t):
        if t in _VT:
            fmt = _VT[t]
            return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return self.str()
        if t == 9:
            et, n = self.u32(), self.u64()
            return [self.val(et) for _ in range(n)]
        raise ValueError(f"bad gguf value type {t}")


def read_header(f):
    """f: binary file-like positioned at 0. Returns (metadata, tensors, data_offset)."""
    b = _Buf(f)
    assert b.read(4) == b"GGUF", "not a GGUF file"
    version = b.u32()
    n_t = b.u64()
    n_kv = b.u64()
    meta = {"__version__": version}
    for _ in range(n_kv):
        k = b.str()
        t = b.u32()
        meta[k] = b.val(t)
    tensors = {}
    for _ in range(n_t):
        name = b.str()
        nd = b.u32()
        dims = [b.u64() for _ in range(nd)]  # ggml order: dims[0] is the fastest (row length)
        ttype = b.u32()
        off = b.u64()
        tname, bs, bpb = GGML_TYPES.get(ttype, (f"T{ttype}", 1, 0))
        nel = int(np.prod(dims))
        tensors[name] = dict(dims=dims, type=tname, offset=off, nbytes=nel // bs * bpb)
    align = meta.get("general.alignment", 32)
    pos = f.tell()
    data_off = (pos + align - 1) // align * align
    return meta, tensors, data_off


class GGUFFile:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.meta, self.tensors, self.data_offset = read_header(f)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(self, name):
        t = self.tensors[name]
        s = self.data_offset + t["offset"]
        return self.mm[s : s + t["nbytes"]]
