import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from mpq_py import allocate, effective_bits, fake_quant
import run_experiment as R


@torch.no_grad()
def calib_loss(model, chunks, device, bs=4):
    tot, cnt = 0.0, 0
    for i in range(0, chunks.shape[0], bs):
        x = chunks[i:i + bs].to(device)
        logits = model(x).logits[:, :-1].float()
        tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
        cnt += x[:, 1:].numel()
    return tot / cnt


def breakdown(plan):
    by_type, by_depth = {}, {}
    depths = [int(n.split(".layers.")[1].split(".")[0]) for n in plan]
    nl = max(depths) + 1
    for n, s in plan.items():
        t = n.split(".")[-1]
        d = ["early", "mid", "late"][min(2, int(n.split(".layers.")[1].split(".")[0]) * 3 // nl)]
        by_type.setdefault(t, {}); by_type[t][s] = by_type[t].get(s, 0) + 1
        by_depth.setdefault(d, {}); by_depth[d][s] = by_depth[d].get(s, 0) + 1
    return by_type, by_depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--gs", type=int, default=64)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--calib-chunks", type=int, default=32)
    ap.add_argument("--calib-seqlen", type=int, default=512)
    ap.add_argument("--targets", type=float, nargs="+", default=[3.5, 3.75, 4.25])
    ap.add_argument("--candidates", nargs="+", default=["Q3", "Q4", "Q8"])
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(device).eval()
    model.config.use_cache = False
    test_ids = R.get_ids(tok, "test", False, None)
    train_ids = R.get_ids(tok, "train", False, None)

    mods = R.block_linears(model)
    orig = {n: m.weight.data.detach().cpu().clone() for n, m in mods.items()}
    numels = {n: w.numel() for n, w in orig.items()}
    print(f"{len(mods)} block linears, {sum(numels.values()) / 1e6:.1f}M params in budget")

    g = torch.Generator().manual_seed(0)
    hi = train_ids.shape[1] - a.calib_seqlen - 1
    starts = torch.randint(0, hi, (a.calib_chunks,), generator=g).tolist()
    chunks = torch.stack([train_ids[0, s:s + a.calib_seqlen] for s in starts])
    base = calib_loss(model, chunks, device)
    print(f"calibration NLL (fp16): {base:.4f}")

    # --- measured per-layer sensitivity: delta NLL when ONLY this layer is quantized
    top = max(a.candidates, key=lambda s: effective_bits(s, a.gs))   # assumed lossless
    measured = [s for s in a.candidates if s != top]
    print(f"measuring sensitivity for {measured} (assuming {top} lossless)")
    sens, t0 = {n: {} for n in mods}, time.time()
    for k, (n, m) in enumerate(mods.items()):
        W = orig[n].float().numpy()
        for s in measured:
            q = torch.from_numpy(fake_quant(W, s, a.gs)).to(m.weight.dtype)
            with torch.no_grad():
                m.weight.data.copy_(q.to(m.weight.device))
            sens[n][s] = max(calib_loss(model, chunks, device) - base, 0.0)
        with torch.no_grad():
            m.weight.data.copy_(orig[n])
        sens[n][top] = 0.0
        run_min = float("inf")                      # more bits must never look worse
        for s in sorted(a.candidates, key=lambda s: effective_bits(s, a.gs)):
            run_min = min(run_min, sens[n][s]); sens[n][s] = run_min
        if k % 20 == 0:
            print(f"  sensitivity {k}/{len(mods)}  ({time.time() - t0:.0f}s)", flush=True)
    json.dump(sens, open(os.path.join(a.out, "sensitivity.json"), "w"), indent=1)

    results, plans = [], {}

    def run(name, plan):
        t = time.time()
        R.apply_plan(mods, orig, plan, a.gs)
        ppl = R.eval_ppl(model, test_ids, a.seqlen, device)
        r = dict(name=name, avg_bits=round(R.avg_bits(plan, numels, a.gs), 3), ppl=round(ppl, 3), plan=R.hist(plan))
        results.append(r)
        print(f"{name:<22} bits={r['avg_bits']:<7} ppl={r['ppl']:<9} {r['plan']}  ({time.time() - t:.0f}s)", flush=True)

    run("fp16", {n: "F16" for n in mods})
    for s in measured:
        run(f"uniform-{s}", {n: s for n in mods})
    for tgt in a.targets:
        plan = allocate(numels, sens, a.candidates, tgt, a.gs)
        plans[f"mixed-loss@{tgt}"] = plan
        run(f"mixed-loss@{tgt}", plan)
        bt, bd = breakdown(plan)
        print("   by type :", bt)
        print("   by depth:", bd)

    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    json.dump(plans, open(os.path.join(a.out, "plans.json"), "w"), indent=1)
    print("\n| config | avg bits | WikiText-2 ppl |\n|---|---|---|")
    for r in results:
        print(f"| {r['name']} | {r['avg_bits']} | {r['ppl']} |")

    if args_export := a.export:
        for tgt in a.targets:
            R.apply_plan(mods, orig, {n: "F16" for n in mods}, a.gs)
            path = os.path.join(a.out, f"model-loss-{tgt}.mpq")
            size = R.export_mpq(model, mods, orig, plans[f"mixed-loss@{tgt}"], a.gs, path,
                                {"arch": "hf-causal-lm", "source_model": a.model, "target_bits": tgt})
            print(f"exported {path}: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
