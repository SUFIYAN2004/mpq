import argparse, json, os
import torch
import run_experiment as R
from mpq_py import effective_bits

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--out", default="results_controls")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).to(device).eval()
model.config.use_cache = False
test_ids = R.get_ids(tok, "test", False, None)
mods = R.block_linears(model)
orig = {n: m.weight.data.detach().cpu().clone() for n, m in mods.items()}

rows = []
for s, gs in [("Q3", 128), ("Q3", 32), ("Q3", 16), ("Q4", 128), ("Q4", 64), ("Q4", 32)]:
    R.apply_plan(mods, orig, {n: s for n in mods}, gs)
    ppl = R.eval_ppl(model, test_ids, a.seqlen, device)
    rows.append(dict(name=f"uniform-{s}-gs{gs}", avg_bits=round(effective_bits(s, gs), 3), ppl=round(ppl, 3)))
    print(rows[-1], flush=True)

json.dump(rows, open(os.path.join(a.out, "results.json"), "w"), indent=1)
print("\n| config | avg bits | WikiText-2 ppl |\n|---|---|---|")
for r in sorted(rows, key=lambda r: r["avg_bits"]):
    print(f"| {r['name']} | {r['avg_bits']} | {r['ppl']} |")
