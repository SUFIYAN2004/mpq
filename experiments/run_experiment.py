import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mpq_py import MPQWriter, allocate, effective_bits, fake_quant, read_mpq
from mpq_py.fileio import load_tensor


def get_ids(tok, split, smoke, vocab):
    if smoke:
        g = torch.Generator().manual_seed(0 if split == "train" else 1)
        return torch.randint(0, vocab, (1, 20000), generator=g)
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids


@torch.no_grad()
def eval_ppl(model, ids, seqlen, device):
    n = ids.shape[1] // seqlen
    nll = 0.0
    for i in range(n):
        x = ids[:, i * seqlen:(i + 1) * seqlen].to(device)
        logits = model(x).logits
        nll += F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="sum").item()
    return math.exp(nll / (n * (seqlen - 1)))


def block_linears(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".layers." in n}


@torch.no_grad()
def collect_h(model, mods, ids, seqlen, nsamples, device):
    acc = {n: torch.zeros(m.in_features, dtype=torch.float64, device=device) for n, m in mods.items()}
    hooks = []
    for n, m in mods.items():
        def pre(mod, inp, n=n):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            acc[n] += (x * x).sum(0).double()
        hooks.append(m.register_forward_pre_hook(pre))
    g = torch.Generator().manual_seed(0)
    hi = ids.shape[1] - seqlen - 1
    for _ in range(nsamples):
        s = int(torch.randint(0, hi, (1,), generator=g))
        model(ids[:, s:s + seqlen].to(device))
    for h in hooks:
        h.remove()
    total = nsamples * seqlen
    return {n: (a / total).float().cpu().numpy() for n, a in acc.items()}


def compute_errs(orig, h, cands, gs):
    errs_mse, errs_act = {}, {}
    for n, w in orig.items():
        W = w.float().numpy()
        errs_mse[n], errs_act[n] = {}, {}
        for s in cands:
            d = (W - fake_quant(W, s, gs)) ** 2
            errs_mse[n][s] = float(d.sum())
            errs_act[n][s] = float((d * h[n][None, :]).sum())
    return errs_mse, errs_act


@torch.no_grad()
def apply_plan(mods, orig, plan, gs):
    for n, m in mods.items():
        s = plan[n]
        if s == "F16":
            m.weight.data.copy_(orig[n])
        else:
            q = torch.from_numpy(fake_quant(orig[n].float().numpy(), s, gs))
            m.weight.data.copy_(q.to(m.weight.dtype))


def avg_bits(plan, numels, gs):
    return sum(effective_bits(plan[n], gs) * numels[n] for n in plan) / sum(numels.values())


def hist(plan):
    out = {}
    for s in plan.values():
        out[s] = out.get(s, 0) + 1
    return dict(sorted(out.items()))


def export_mpq(model, mods, orig, plan, gs, path, meta):
    w = MPQWriter()
    for k, v in meta.items():
        w.meta(k, v)
    w.meta("config_json", model.config.to_json_string())
    w.meta("group_size", gs)
    qname = {n + ".weight": n for n in mods}
    seen = {}
    for name, t in model.state_dict().items():
        ptr = t.data_ptr()
        if ptr in seen:
            w.meta(f"tied:{name}", seen[ptr])
            continue
        seen[ptr] = name
        if name in qname:
            w.add_tensor(name, orig[qname[name]].float().numpy(), plan[qname[name]], gs)
        else:
            w.add_tensor(name, t.detach().float().cpu().numpy(), "F16", gs)
    w.save(path)
    _, ts = read_mpq(path)
    for n in list(mods)[:3]:
        a = load_tensor(ts[n + ".weight"])
        b = fake_quant(orig[n].float().numpy(), plan[n], gs) if plan[n] != "F16" else orig[n].float().numpy()
        assert np.array_equal(a, b), n
    return os.path.getsize(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--gs", type=int, default=64)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--calib-samples", type=int, default=64)
    ap.add_argument("--calib-seqlen", type=int, default=512)
    ap.add_argument("--targets", type=float, nargs="+", default=[3.25, 4.25])
    ap.add_argument("--candidates", nargs="+", default=["Q2", "Q3", "Q4", "Q8"])
    ap.add_argument("--max-eval-tokens", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
    if a.smoke:
        cfg = LlamaConfig(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
                          tie_word_embeddings=True)
        torch.manual_seed(0)
        model, tok = LlamaForCausalLM(cfg).to(dtype).to(device), None
        a.seqlen, a.calib_samples, a.calib_seqlen = 128, 8, 64
        vocab = cfg.vocab_size
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(device)
        vocab = None
    model.eval()
    model.config.use_cache = False

    test_ids = get_ids(tok, "test", a.smoke, vocab)
    if a.max_eval_tokens:
        test_ids = test_ids[:, :a.max_eval_tokens]
    train_ids = get_ids(tok, "train", a.smoke, vocab)

    mods = block_linears(model)
    orig = {n: m.weight.data.detach().cpu().clone() for n, m in mods.items()}
    numels = {n: w.numel() for n, w in orig.items()}
    print(f"{len(mods)} block linears, {sum(numels.values()) / 1e6:.1f}M params in budget, device={device}")

    results = []

    def run(name, plan):
        t = time.time()
        apply_plan(mods, orig, plan, a.gs)
        ppl = eval_ppl(model, test_ids, a.seqlen, device)
        r = dict(name=name, avg_bits=round(avg_bits(plan, numels, a.gs), 3), ppl=round(ppl, 3), plan=hist(plan))
        results.append(r)
        print(f"{name:<22} bits={r['avg_bits']:<7} ppl={r['ppl']:<9} {r['plan']}  ({time.time() - t:.0f}s)", flush=True)

    run("fp16", {n: "F16" for n in mods})
    for s in ["Q8", "Q4", "Q3", "Q2"]:
        run(f"uniform-{s}", {n: s for n in mods})

    print("collecting calibration statistics...")
    h = collect_h(model, mods, train_ids, a.calib_seqlen, a.calib_samples, device)
    print("computing per-layer errors...")
    e_mse, e_act = compute_errs(orig, h, a.candidates, a.gs)

    plans = {}
    for tgt in a.targets:
        for tag, errs in [("mse", e_mse), ("act", e_act)]:
            plan = allocate(numels, errs, a.candidates, tgt, a.gs)
            plans[f"mixed-{tag}@{tgt}"] = plan
            run(f"mixed-{tag}@{tgt}", plan)

    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    json.dump(plans, open(os.path.join(a.out, "plans.json"), "w"), indent=1)

    print("\n| config | avg bits | WikiText-2 ppl |\n|---|---|---|")
    for r in results:
        print(f"| {r['name']} | {r['avg_bits']} | {r['ppl']} |")

    if not a.skip_export:
        fp16_bytes = sum(p.numel() for p in model.state_dict().values()) * 2
        for tgt in a.targets:
            path = os.path.join(a.out, f"model-act-{tgt}.mpq")
            apply_plan(mods, orig, {n: "F16" for n in mods}, a.gs)
            size = export_mpq(model, mods, orig, plans[f"mixed-act@{tgt}"], a.gs, path,
                              {"arch": "hf-causal-lm", "source_model": a.model, "target_bits": tgt})
            print(f"exported {path}: {size / 1e6:.1f} MB  (fp16 model {fp16_bytes / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
