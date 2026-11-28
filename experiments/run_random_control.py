import json, random
import torch
import run_experiment as R
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, GS = "Qwen/Qwen2.5-0.5B", 64
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(device).eval()
model.config.use_cache = False
test_ids = R.get_ids(tok, "test", False, None)
mods = R.block_linears(model)
orig = {n: m.weight.data.detach().cpu().clone() for n, m in mods.items()}
numels = {n: w.numel() for n, w in orig.items()}

plans = json.load(open("results_v2/plans.json"))
rows = []
for key in ["mixed-loss@3.5", "mixed-loss@3.75"]:
    plan = plans[key]
    groups = {}
    for n in plan:
        groups.setdefault(numels[n], []).append(n)       # same-shape layers are interchangeable
    for seed in range(3):
        rng, new = random.Random(seed), {}
        for names in groups.values():
            vals = [plan[n] for n in names]
            rng.shuffle(vals)
            new.update(dict(zip(names, vals)))
        assert abs(R.avg_bits(new, numels, GS) - R.avg_bits(plan, numels, GS)) < 1e-9
        R.apply_plan(mods, orig, new, GS)
        ppl = R.eval_ppl(model, test_ids, 2048, device)
        rows.append(dict(name=f"random@{key.split('@')[1]}-seed{seed}", avg_bits=round(R.avg_bits(new, numels, GS), 3), ppl=round(ppl, 3)))
        print(rows[-1], flush=True)

json.dump(rows, open("results_v2/random_control.json", "w"), indent=1)
print("\n| config | avg bits | WikiText-2 ppl |\n|---|---|---|")
for r in rows:
    print(f"| {r['name']} | {r['avg_bits']} | {r['ppl']} |")
