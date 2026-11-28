import numpy as np

SCHEMES = {"F32": (0, 32), "F16": (1, 16), "Q8": (2, 8), "Q4": (3, 4), "Q3": (4, 3), "Q2": (5, 2)}
ID2NAME = {v[0]: k for k, v in SCHEMES.items()}


def bits(s):
    return SCHEMES[s][1]


def is_quantized(s):
    return s not in ("F32", "F16")


def effective_bits(s, gs):
    return bits(s) + (16.0 / gs if is_quantized(s) else 0.0)


def encoded_size(s, n, gs):
    if s == "F32":
        return n * 4
    if s == "F16":
        return n * 2
    ng = -(-n // gs)
    return ng * 2 + (n * bits(s) + 7) // 8


def _round_away(x):
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))


def _group_quant(w, s, gs):
    b = bits(s)
    qmax = np.float32((1 << (b - 1)) - 1)
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    n = w.size
    ng = -(-n // gs)
    wp = np.pad(w, (0, ng * gs - n)).reshape(ng, gs)
    amax = np.abs(wp).max(axis=1)
    sh = (amax / qmax).astype(np.float16)
    sc = sh.astype(np.float32)
    ok = (sc > 0) & np.isfinite(sc)
    safe = np.where(ok, sc, np.float32(1))
    q = np.clip(_round_away(wp / safe[:, None]), -qmax, qmax)
    q = np.where(ok[:, None], q, np.float32(0))
    return q.astype(np.int32), sh, sc, n


def fake_quant(w, s, gs):
    shape = np.shape(w)
    if s == "F32":
        return np.asarray(w, dtype=np.float32)
    if s == "F16":
        return np.asarray(w, dtype=np.float16).astype(np.float32)
    q, _, sc, n = _group_quant(w, s, gs)
    return (q.astype(np.float32) * sc[:, None]).reshape(-1)[:n].reshape(shape)


def pack(vals, nbits):
    v = np.asarray(vals, dtype=np.uint32).reshape(-1)
    bitmat = ((v[:, None] >> np.arange(nbits, dtype=np.uint32)) & 1).astype(np.uint8)
    return np.packbits(bitmat.reshape(-1), bitorder="little").tobytes()


def unpack(buf, nbits, count):
    a = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")[: count * nbits]
    a = a.reshape(count, nbits).astype(np.uint32)
    return (a << np.arange(nbits, dtype=np.uint32)).sum(axis=1)


def encode(w, s, gs):
    w = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    if s == "F32":
        return w.astype("<f4").tobytes()
    if s == "F16":
        return w.astype("<f2").tobytes()
    q, sh, _, _ = _group_quant(w, s, gs)
    off = 1 << (bits(s) - 1)
    return sh.astype("<f2").tobytes() + pack((q + off).reshape(-1)[: w.size], bits(s))


def decode(buf, s, gs, n):
    if len(buf) != encoded_size(s, n, gs):
        raise ValueError(f"size mismatch for {s}: {len(buf)} vs {encoded_size(s, n, gs)}")
    if s == "F32":
        return np.frombuffer(buf, dtype="<f4").astype(np.float32)
    if s == "F16":
        return np.frombuffer(buf, dtype="<f2").astype(np.float32)
    ng = -(-n // gs)
    sc = np.frombuffer(buf[: ng * 2], dtype="<f2").astype(np.float32)
    codes = unpack(buf[ng * 2:], bits(s), n).astype(np.int32) - (1 << (bits(s) - 1))
    codes = np.pad(codes, (0, ng * gs - n)).reshape(ng, gs).astype(np.float32)
    return (codes * sc[:, None]).reshape(-1)[:n]
