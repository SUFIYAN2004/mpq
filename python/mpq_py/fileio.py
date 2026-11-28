import struct
import zlib
import numpy as np
from .codec import SCHEMES, ID2NAME, encode, decode, is_quantized

MAGIC, VERSION, ALIGN, HEADER = b"MPQ1", 1, 64, 32


def _up(x):
    return (x + ALIGN - 1) // ALIGN * ALIGN


class MPQWriter:
    def __init__(self):
        self.metadata, self.tensors = [], []

    def meta(self, k, v):
        self.metadata.append((str(k), str(v)))

    def add_tensor(self, name, array, scheme, group_size=64):
        a = np.asarray(array)
        if any(t[0] == name for t in self.tensors):
            raise ValueError(f"duplicate tensor {name}")
        gs = group_size if is_quantized(scheme) else 0
        data = encode(a, scheme, max(gs, 1))
        self.tensors.append((name, list(a.shape), SCHEMES[scheme][0], gs, data))

    def save(self, path):
        meta = struct.pack("<I", len(self.metadata))
        for k, v in self.metadata:
            for s in (k, v):
                b = s.encode()
                meta += struct.pack("<I", len(b)) + b
        index, cursor, offs = b"", 0, []
        for name, shape, sid, gs, data in self.tensors:
            cursor = _up(cursor)
            offs.append(cursor)
            nb = name.encode()
            index += struct.pack("<I", len(nb)) + nb + struct.pack("<I", len(shape))
            index += b"".join(struct.pack("<Q", d) for d in shape)
            index += struct.pack("<IIQQI", sid, gs, cursor, len(data), zlib.crc32(data) & 0xFFFFFFFF)
            cursor += len(data)
        with open(path, "wb") as f:
            f.write(MAGIC + struct.pack("<IQQQ", VERSION, len(self.tensors), len(meta), len(index)))
            f.write(meta + index)
            head = HEADER + len(meta) + len(index)
            f.write(b"\0" * (_up(head) - head))
            pos = 0
            for (_, _, _, _, data), off in zip(self.tensors, offs):
                f.write(b"\0" * (off - pos) + data)
                pos = off + len(data)


def read_mpq(path):
    buf = open(path, "rb").read()
    if buf[:4] != MAGIC:
        raise ValueError("not an MPQ file")
    ver, count, mlen, ilen = struct.unpack_from("<IQQQ", buf, 4)
    assert ver == VERSION
    p = HEADER

    def u32(q):
        return struct.unpack_from("<I", buf, q)[0], q + 4

    meta, q = {}, p
    n, q = u32(q)
    for _ in range(n):
        kl, q = u32(q); k = buf[q:q + kl].decode(); q += kl
        vl, q = u32(q); v = buf[q:q + vl].decode(); q += vl
        meta[k] = v
    data_start = _up(HEADER + mlen + ilen)
    q = HEADER + mlen
    out = {}
    for _ in range(count):
        nl, q = u32(q); name = buf[q:q + nl].decode(); q += nl
        nd, q = u32(q)
        shape = list(struct.unpack_from(f"<{nd}Q", buf, q)); q += 8 * nd
        sid, gs, off, size, crc = struct.unpack_from("<IIQQI", buf, q); q += 28
        raw = buf[data_start + off: data_start + off + size]
        if zlib.crc32(raw) & 0xFFFFFFFF != crc:
            raise ValueError(f"{name}: crc mismatch")
        out[name] = dict(shape=shape, scheme=ID2NAME.get(sid), group_size=gs, raw=raw)
    return meta, out


def load_tensor(entry):
    n = int(np.prod(entry["shape"]))
    return decode(entry["raw"], entry["scheme"], max(entry["group_size"], 1), n).reshape(entry["shape"])
