# MPQ: Mixed-Precision Quantized model format

A small container format for quantized LLM weights where **each tensor can use a different bit width**,
plus experiments on how to choose those bit widths. Rust reference implementation of the format, and a
Python/NumPy codec that decodes bit-identically to it (tested).

Status: research prototype. No inference kernels yet.

## Results

Only transformer-block Linear layers are quantized and counted in "avg bits"; embeddings, lm_head and
norms stay FP16. Quantizer: symmetric round-to-nearest, f16 group scales (group size 64 unless noted).
**Mixed** = per-layer bit widths from {Q3, Q4, Q8}, allocated greedily from *measured* sensitivity: the
increase in calibration loss (32 x 512-token WikiText-2 train chunks) when only that layer is quantized;
Q8 is treated as lossless. Metric: perplexity at sequence length 2048, simulated (quantize, then dequantize).

### Qwen2.5-0.5B, WikiText-2 test (FP16 = 13.07)

| config | avg bits | ppl |
|---|---|---|
| uniform Q3, group 32 | 3.5 | 57.4 |
| random allocation, same budget (3 seeds) | 3.5 | 40.5 / 41.0 / 45.3 |
| **mixed** | 3.5 | **27.1** |
| random allocation, same budget (3 seeds) | 3.75 | 23.7 / 25.9 / 31.9 |
| **mixed** | 3.75 | **21.2** |
| uniform Q3, group 16 | 4.0 | 30.0 |
| uniform Q4, group 128 | 4.125 | 18.2 |
| uniform Q4, group 64 | 4.25 | 15.97 |
| mixed | 4.25 | 16.27 |
| uniform Q4, group 32 | 4.5 | 15.28 |

### SmolLM2-360M, WikiText-2 test (FP16 = 11.46)

| config | avg bits | ppl |
|---|---|---|
| uniform Q3, group 32 | 3.5 | 76.9 |
| **mixed** | 3.5 | **25.6** |
| **mixed** | 3.75 | **19.35** |
| uniform Q3, group 16 | 4.0 | 39.3 |
| uniform Q4, group 128 | 4.125 | 15.52 |
| uniform Q4, group 64 | 4.25 | 14.45 |
| mixed | 4.25 | 14.39 |
| uniform Q4, group 32 | 4.5 | 14.20 |

### Qwen2.5-0.5B on C4 (plans chosen from WikiText-2 only; FP16 = 19.68)

| config | avg bits | ppl |
|---|---|---|
| uniform Q3, group 32 | 3.5 | 71.4 |
| mixed | 3.5 | 37.9 |
| mixed | 3.75 | 31.1 |
| uniform Q4, group 64 | 4.25 | 23.90 |
| mixed | 4.25 | 24.18 |

### Findings

* Below about 4 bits/weight, measured-sensitivity mixed precision gives roughly 2-3x lower perplexity than
  uniform quantization at the same bit budget, on both models, and the Qwen plans transfer to C4.
* At about 4.25 bits there is no gain (within noise).
* On Qwen, a random allocation with the same budget is clearly worse at 3.5 bits and mostly worse at 3.75,
  so the gain is not only from mixing bit widths.
* Cheap proxies failed. Weight-space error, and much worse an activation-weighted error proxy, produced
  allocations worse than uniform (first experiment, in `results/`). Measuring per-layer loss directly was needed.
* v_proj is the most sensitive layer type in both models; MLP and o_proj tolerate low bits; early layers
  tolerate low bits better than late ones.

### Not tested

Models above 0.5B parameters; non-Llama-style architectures; the random-allocation control on SmolLM;
comparison against GPTQ/AWQ/GGUF K-quants (better rounding would likely shift every row); real inference
kernels. Sensitivity measurement costs about 7-8 minutes per model at this size and grows with it.

## Format (all little-endian)

    header   32 B : "MPQ1" | version u32 | tensor_count u64 | meta_len u64 | index_len u64
    metadata      : u32 n, then n x (u32 klen, key, u32 vlen, value)
    index         : per tensor: u32 nlen, name | u32 ndim, u64 dims[] | u32 scheme_id |
                    u32 group_size | u64 offset | u64 size | u32 crc32
    padding       : zeros to a 64-byte boundary
    data          : each tensor starts on a 64-byte boundary (offset relative to data start)

| id | scheme | payload |
|---|---|---|
| 0 | F32 | raw f32 |
| 1 | F16 | raw f16 |
| 2-5 | Q8 / Q4 / Q3 / Q2 | ceil(n/gs) f16 scales, then n codes bit-packed LSB first. w = (code - 2^(b-1)) * scale, scale = max abs / (2^(b-1) - 1) per group of gs consecutive weights |

IDs are never reused; readers must list but skip unknown IDs; every tensor has a CRC32.
Q2 has only three levels in this scheme and is unusable in practice (perplexity in the millions).

## Layout

    src/               Rust: format reader/writer, codec, allocator, CLI (mpq demo|info|dump)
    python/mpq_py/     NumPy codec, writer/reader, allocator (bit-identical to Rust)
    experiments/       run_experiment.py (first experiment, proxy allocators)
                       run_v2.py (measured sensitivity), run_controls.py (group-size baselines),
                       run_random_control.py, run_c4_check.py
    tests/             pytest, including Python-writes / Rust-reads check
    notebooks/         Colab notebook

## Reproduce

    cargo test && cargo build --release
    pip install -e . pytest && pytest -q tests
    PYTHONPATH=python python experiments/run_v2.py --model Qwen/Qwen2.5-0.5B --out results_v2
    PYTHONPATH=python python experiments/run_controls.py
    PYTHONPATH=python python experiments/run_random_control.py
    PYTHONPATH=python python experiments/run_c4_check.py
