"""Tests for the MPQ Python codec, file format, allocator and the README's numbers.

No GPU and no network. From the repository root:

    python -m pytest -q          (or: python -m unittest discover -s tests -v)

Not covered: the Rust implementation, the model experiments themselves (they need a
GPU and downloads), and real inference.
"""
import glob
import json
import os
import re
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from mpq_py import (SCHEMES, MPQWriter, bits, decode, effective_bits, encode,  # noqa: E402
                    encoded_size, fake_quant, pack, read_mpq, unpack)
from mpq_py.alloc import allocate  # noqa: E402
from mpq_py.fileio import load_tensor  # noqa: E402

QUANT = ("Q8", "Q4", "Q3", "Q2")
RNG = np.random.default_rng(1234)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def write_bytes(path, data):
    with open(path, "wb") as f:
        f.write(data)


def load_json(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return json.load(f)


def weights(n, scale=0.05):
    return (RNG.standard_normal(n) * scale).astype(np.float32)


# --------------------------------------------------------------------------
# Codec
# --------------------------------------------------------------------------
class Codec(unittest.TestCase):
    def test_decode_equals_fake_quant_and_sizes_match(self):
        for s in QUANT:
            for gs in (16, 32, 64, 128):
                for n in (1, 7, 63, 64, 65, 1000, 4097):
                    w = weights(n)
                    buf = encode(w, s, gs)
                    self.assertEqual(len(buf), encoded_size(s, n, gs), (s, gs, n))
                    self.assertTrue(np.array_equal(decode(buf, s, gs, n), fake_quant(w, s, gs)),
                                    f"decode != fake_quant for {s} gs={gs} n={n}")

    def test_error_is_at_most_half_a_step(self):
        # Q2 has too few levels for this bound to be meaningful, so it is excluded.
        for s in ("Q8", "Q4", "Q3"):
            for gs in (16, 64):
                w = weights(1000)
                ng = -(-w.size // gs)
                wp = np.pad(w, (0, ng * gs - w.size)).reshape(ng, gs)
                qmax = (1 << (bits(s) - 1)) - 1
                step = (np.abs(wp).max(axis=1) / qmax).astype(np.float16).astype(np.float32)
                err = np.abs(np.pad(w - fake_quant(w, s, gs), (0, ng * gs - w.size))).reshape(ng, gs)
                self.assertTrue((err.max(axis=1) <= step / 2 + 1e-6).all(), (s, gs))

    def test_float_schemes(self):
        w = weights(100)
        self.assertTrue(np.array_equal(decode(encode(w, "F32", 64), "F32", 64, 100), w))
        self.assertTrue(np.array_equal(decode(encode(w, "F16", 64), "F16", 64, 100),
                                       w.astype(np.float16).astype(np.float32)))

    def test_decode_rejects_wrong_length(self):
        buf = encode(weights(100), "Q4", 64)
        with self.assertRaises(ValueError):
            decode(buf[:-1], "Q4", 64, 100)

    def test_all_zero_group_stays_zero(self):
        w = np.zeros(128, dtype=np.float32)
        for s in QUANT:
            self.assertTrue((fake_quant(w, s, 64) == 0).all(), s)

    def test_nan_corrupts_its_group_loudly(self):
        # A NaN weight is not silently turned into a number: its whole group decodes to NaN.
        w = weights(128)
        w[3] = np.nan
        out = fake_quant(w, "Q4", 64)
        self.assertTrue(np.isnan(out[:64]).all())
        self.assertFalse(np.isnan(out[64:]).any())

    def test_effective_bits_match_the_readme_labels(self):
        self.assertEqual(effective_bits("Q3", 32), 3.5)
        self.assertEqual(effective_bits("Q3", 16), 4.0)
        self.assertEqual(effective_bits("Q4", 128), 4.125)
        self.assertEqual(effective_bits("Q4", 64), 4.25)
        self.assertEqual(effective_bits("Q4", 32), 4.5)
        self.assertEqual(effective_bits("F16", 64), 16.0)

    def test_scheme_ids_are_stable(self):
        # The README says IDs are never reused.
        self.assertEqual({k: v[0] for k, v in SCHEMES.items()},
                         {"F32": 0, "F16": 1, "Q8": 2, "Q4": 3, "Q3": 4, "Q2": 5})


class Packing(unittest.TestCase):
    def test_round_trip_for_every_width(self):
        for nbits in range(1, 9):
            for n in (1, 5, 8, 9, 100):
                v = RNG.integers(0, 1 << nbits, n)
                self.assertTrue(np.array_equal(unpack(pack(v, nbits), nbits, n), v), (nbits, n))

    def test_packed_length(self):
        for nbits in (2, 3, 4, 8):
            self.assertEqual(len(pack(np.zeros(10, dtype=np.uint32), nbits)), (10 * nbits + 7) // 8)


# --------------------------------------------------------------------------
# File format
# --------------------------------------------------------------------------
def build_file(path):
    w = MPQWriter()
    w.meta("arch", "test")
    w.meta("note", "round trip")
    arrays = {}
    spec = {"a.f32": ("F32", (3, 5)), "b.f16": ("F16", (7,)), "c.q8": ("Q8", (10, 13)),
            "d.q4": ("Q4", (64, 3)), "e.q3": ("Q3", (5, 5, 5))}
    for name, (scheme, shape) in spec.items():
        arrays[name] = RNG.standard_normal(shape).astype(np.float32)
        w.add_tensor(name, arrays[name], scheme, 32)
    w.save(path)
    return spec, arrays


class FileFormat(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "t.mpq")
        self.spec, self.arrays = build_file(self.path)

    def test_round_trip(self):
        meta, tensors = read_mpq(self.path)
        self.assertEqual(meta, {"arch": "test", "note": "round trip"})
        self.assertEqual(set(tensors), set(self.spec))
        for name, (scheme, _) in self.spec.items():
            got = load_tensor(tensors[name])
            ref = self.arrays[name] if scheme == "F32" else fake_quant(self.arrays[name], scheme, 32)
            self.assertEqual(got.shape, ref.shape, name)
            self.assertTrue(np.array_equal(got, ref), name)
            self.assertEqual(tensors[name]["scheme"], scheme)

    def test_header_and_alignment(self):
        buf = read_bytes(self.path)
        self.assertEqual(buf[:4], b"MPQ1")
        version, count, mlen, ilen = struct.unpack_from("<IQQQ", buf, 4)
        self.assertEqual((version, count), (1, len(self.spec)))
        q, offsets = 32 + mlen, []
        for _ in range(count):
            nlen = struct.unpack_from("<I", buf, q)[0]
            q += 4 + nlen
            ndim = struct.unpack_from("<I", buf, q)[0]
            q += 4 + 8 * ndim
            _, _, off, _, _ = struct.unpack_from("<IIQQI", buf, q)
            q += 28
            offsets.append(off)
        self.assertTrue(all(o % 64 == 0 for o in offsets), offsets)
        data_start = -(-(32 + mlen + ilen) // 64) * 64
        self.assertEqual(data_start % 64, 0)

    def test_corruption_is_detected_by_crc(self):
        buf = bytearray(read_bytes(self.path))
        buf[-3] ^= 0xFF
        bad = os.path.join(self.dir, "bad.mpq")
        write_bytes(bad, bytes(buf))
        with self.assertRaises(ValueError):
            read_mpq(bad)

    def test_rejects_non_mpq_files(self):
        junk = os.path.join(self.dir, "junk.mpq")
        write_bytes(junk, b"NOPE" + b"\0" * 64)
        with self.assertRaises(ValueError):
            read_mpq(junk)

    def test_duplicate_tensor_names_are_rejected(self):
        w = MPQWriter()
        w.add_tensor("x", np.zeros(4), "F32")
        with self.assertRaises(ValueError):
            w.add_tensor("x", np.zeros(4), "F32")

    def test_unknown_scheme_id_is_listed_but_not_decoded(self):
        buf = bytearray(read_bytes(self.path))
        _, _, mlen, _ = struct.unpack_from("<IQQQ", buf, 4)
        q = 32 + mlen
        nlen = struct.unpack_from("<I", buf, q)[0]
        q += 4 + nlen
        ndim = struct.unpack_from("<I", buf, q)[0]
        q += 4 + 8 * ndim
        struct.pack_into("<I", buf, q, 99)            # scheme id of the first tensor
        odd = os.path.join(self.dir, "odd.mpq")
        write_bytes(odd, bytes(buf))
        _, tensors = read_mpq(odd)
        self.assertIn(None, [t["scheme"] for t in tensors.values()])
        self.assertEqual(len(tensors), len(self.spec))

    def test_file_is_smaller_than_fp16(self):
        w = MPQWriter()
        a = weights(64 * 1024)
        w.add_tensor("big", a, "Q4", 64)
        p = os.path.join(self.dir, "q4.mpq")
        w.save(p)
        self.assertLess(os.path.getsize(p), a.size * 2 * 0.3)


# --------------------------------------------------------------------------
# Allocator
# --------------------------------------------------------------------------
def toy_problem():
    names = [f"l{i}" for i in range(12)]
    numels = {n: 1000 * (1 + i % 3) for i, n in enumerate(names)}
    sens = {}
    for i, n in enumerate(names):
        k = 10.0 if i % 4 == 0 else 1.0                 # every 4th layer is sensitive
        sens[n] = {"Q3": k, "Q4": k * 0.3, "Q8": 0.0}
    return names, numels, sens


def avg_bits(plan, numels, gs=64):
    return sum(numels[n] * effective_bits(plan[n], gs) for n in plan) / sum(numels.values())


def predicted_loss(plan, sens):
    return sum(sens[n][plan[n]] for n in plan)


class Allocator(unittest.TestCase):
    def setUp(self):
        self.names, self.numels, self.sens = toy_problem()

    def plan(self, target):
        return allocate(self.numels, self.sens, ["Q3", "Q4", "Q8"], target, 64)

    def test_never_exceeds_a_feasible_budget(self):
        for target in (3.25, 3.5, 4.0, 4.25, 5.0, 6.0, 8.25):
            self.assertLessEqual(avg_bits(self.plan(target), self.numels), target + 1e-9, target)

    def test_more_budget_never_predicts_more_loss(self):
        prev = float("inf")
        for target in (3.25, 3.5, 4.0, 4.25, 5.0, 6.0, 8.25):
            loss = predicted_loss(self.plan(target), self.sens)
            self.assertLessEqual(loss, prev + 1e-9, target)
            prev = loss

    def test_sensitive_layers_get_bits_first(self):
        plan = self.plan(4.0)
        rank = {"Q3": 0, "Q4": 1, "Q8": 2}
        sensitive = [rank[plan[n]] for i, n in enumerate(self.names) if i % 4 == 0]
        others = [rank[plan[n]] for i, n in enumerate(self.names) if i % 4 != 0]
        self.assertGreater(sum(sensitive) / len(sensitive), sum(others) / len(others))

    def test_budget_matching_the_top_scheme_gives_all_top(self):
        plan = self.plan(8.25)
        self.assertEqual(set(plan.values()), {"Q8"})

    def test_minimum_budget_gives_the_lowest_scheme(self):
        self.assertEqual(set(self.plan(3.25).values()), {"Q3"})

    def test_beats_uniform_at_equal_budget(self):
        # Uniform Q4 costs 4.25 bits. A plan with the same budget must not predict more loss.
        uniform = {n: "Q4" for n in self.names}
        self.assertLessEqual(predicted_loss(self.plan(4.25), self.sens),
                             predicted_loss(uniform, self.sens) + 1e-9)

    @unittest.expectedFailure
    def test_budget_below_the_minimum_is_reported(self):
        """KNOWN ISSUE: a target below the cheapest scheme (3.25 bits here) silently returns
        the cheapest plan, which exceeds the requested budget. Expected: an error.
        Remove @expectedFailure once allocate() raises for infeasible targets."""
        with self.assertRaises(ValueError):
            self.plan(2.0)


# --------------------------------------------------------------------------
# The README's claims against the stored results
# --------------------------------------------------------------------------
with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as _f:
    README = _f.read()


def stored_results():
    entries = []
    for path in glob.glob(os.path.join(ROOT, "results*", "*.json")):
        if os.path.basename(path) in ("plans.json", "sensitivity.json"):
            continue
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            for r in data:
                if isinstance(r, dict) and "ppl" in r:
                    entries.append((r["ppl"], r.get("avg_bits"), r["name"], path))
    return entries


class ReadmeMatchesStoredResults(unittest.TestCase):
    ROW = re.compile(r"^\|\s*(?P<cfg>[^|]+?)\s*\|\s*(?P<bits>\d+(?:\.\d+)?)\s*\|\s*(?P<ppl>[^|]+?)\s*\|$", re.M)

    def test_every_perplexity_in_the_readme_tables_is_in_the_results_files(self):
        entries = stored_results()
        self.assertGreater(len(entries), 30, "results files not found")
        rows = list(self.ROW.finditer(README))
        self.assertGreaterEqual(len(rows), 20, "could not find the README results tables")
        missing = []
        for m in rows:
            bits_ = float(m["bits"])
            for value in re.findall(r"\d+(?:\.\d+)?", m["ppl"].replace("**", "")):
                v = float(value)
                ok = any(abs(p - v) <= 0.051 and (b is None or abs(b - bits_) <= 0.01)
                         for p, b, _, _ in entries)
                if not ok:
                    missing.append((m["cfg"], bits_, v))
        self.assertEqual(missing, [], f"README numbers with no matching stored result: {missing}")

    def test_fp16_baselines(self):
        ppls = [round(p, 2) for p, _, name, _ in stored_results() if name == "fp16"]
        for expected in (13.07, 11.46, 19.68):
            self.assertIn(expected, ppls)
            self.assertIn(f"{expected}", README)

    def test_headline_claim_holds_in_the_data(self):
        # README: below ~4 bits, measured-sensitivity mixed precision gives roughly 2-3x
        # lower perplexity than uniform at the same bit budget.
        by_name = {r[2]: r[0] for r in stored_results() if "results_v2" in r[3] or "controls" in r[3]}
        self.assertLess(by_name["mixed-loss@3.5"] * 2, by_name["uniform-Q3-gs32"])

    def test_random_control_is_worse_than_measured_allocation(self):
        rows = load_json("results_v2", "random_control.json")
        mixed = {r["name"]: r["ppl"] for r in load_json("results_v2", "results.json")}
        for budget, key in ((3.5, "mixed-loss@3.5"), (3.75, "mixed-loss@3.75")):
            seeds = [r["ppl"] for r in rows if r["name"].startswith(f"random@{budget}-")]
            self.assertEqual(len(seeds), 3)
            self.assertLess(mixed[key], min(seeds), budget)

    def test_no_gain_at_4_25_bits_is_stated_honestly(self):
        res = {r["name"]: r["ppl"] for r in load_json("results_v2", "results.json")}
        self.assertGreaterEqual(res["mixed-loss@4.25"], res["uniform-Q4"] * 0.98)
        self.assertIn("no gain", README)


class RepositoryHygiene(unittest.TestCase):
    def test_layout_section_points_at_things_that_exist(self):
        block = README.split("## Layout", 1)[1].split("##", 1)[0]
        missing = []
        for line in block.splitlines():
            m = re.match(r"^\s{4}(\S+/)\s", line)
            if m and not os.path.isdir(os.path.join(ROOT, m.group(1))):
                missing.append(m.group(1))
        # git does not track empty folders, so an empty notebooks/ also counts as missing
        nb = os.path.join(ROOT, "notebooks")
        if os.path.isdir(nb) and not os.listdir(nb):
            missing.append("notebooks/ (empty)")
        self.assertEqual(missing, [], f"README layout lists folders that are missing or empty: {missing}")

    def test_experiment_scripts_listed_in_the_readme_exist(self):
        for script in re.findall(r"experiments/(run_\w+\.py)", README):
            self.assertTrue(os.path.exists(os.path.join(ROOT, "experiments", script)), script)

    def test_no_secrets(self):
        pattern = re.compile(r"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{32,}")
        for path in glob.glob(os.path.join(ROOT, "**", "*"), recursive=True):
            if os.path.isfile(path) and path.endswith((".py", ".json", ".md", ".toml", ".ipynb")):
                with open(path, encoding="utf-8", errors="ignore") as f:
                    self.assertIsNone(pattern.search(f.read()), path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
