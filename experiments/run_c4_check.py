import json
import torch
import run_experiment as R
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, SEQ, NCHUNK = "Qwen/Qwen2.5-0.5B", 2048, 128
device = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(device).eval()
model.config.use_cache = False

ds = load_dataset("allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"}, split="validation")
text = "\n\n".join(ds.select(range(1100))["text"])
ids = tok(text, return_tensors="pt").input_ids[:, :NCHUNK * SEQ]
print("C4 tokens:", ids.shape[1])

mods = R.block_linears(model)
orig = {n: m.weight.data.detach().cpu().clone() for n, m in mods.items()}
numels = {n: w.numel() for n, w in orig.items()}
plans = json.load(open("results_v2/plans.json"))

configs = [("fp16", {n: "F16" for n in mods}, 64),
           ("uniform-Q3-gs32 (3.5b)", {n: "Q3" for n in mods}, 32),
           ("uniform-Q4-gs64 (4.25b)", {n: "Q4" for n in mods}, 64)]
configs += [(k, plans[k], 64) for k in ["mixed-loss@3.5", "mixed-loss@3.75", "mixed-loss@4.25"]]

rows = []
for name, plan, gs in configs:
    R.apply_plan(mods, orig, plan, gs)
    ppl = R.eval_ppl(model, ids, SEQ, device)
    rows.append(dict(name=name, ppl=round(ppl, 3)))
    print(rows[-1], flush=True)
json.dump(rows, open("results_v2/c4_check.json", "w"), indent=1)

print("\n| config | C4 ppl |\n|---|---|")
for r in rows:
    print(f"| {r['name']} | {r['ppl']} |")
