"""Where does the zero-shot transplant lose bits? Split the loss by how each target token was aligned."""

import collections
import json
import math
import sys
from pathlib import Path

import torch

from evaluate import eval_segments, load

path = sys.argv[1] if len(sys.argv) > 1 else "models/gemma4-e2b-qwen3.5tok"
model, tok = load(path)
kinds = json.load(open(Path(path) / "alignment.json"))["kind"]
bos = model.config.bos_token_id
bits, count = collections.Counter(), collections.Counter()
for name, segs in eval_segments().items():
    for s in segs[:30]:
        x = torch.tensor([[bos] + tok(s, add_special_tokens=False)["input_ids"]]).to(model.device)
        with torch.no_grad():
            loss = torch.nn.functional.cross_entropy(model(input_ids=x).logits[0, :-1].float(), x[0, 1:], reduction="none")
        for t, l in zip(x[0, 1:].tolist(), loss.tolist()):
            bits[name, kinds[t]] += l / math.log(2)
            count[name, kinds[t]] += 1
        if model.device.type == "mps":
            torch.mps.empty_cache()
out = {}
for (name, kind), n in sorted(count.items()):
    total_n = sum(v for (a, _), v in count.items() if a == name)
    total_b = sum(v for (a, _), v in bits.items() if a == name)
    out[f"{name}/{kind}"] = {"share_of_tokens": n / total_n, "bits_per_token": bits[name, kind] / n, "share_of_loss": bits[name, kind] / total_b}
    print(f"{name:9s} {kind:6s} {n / total_n:6.1%} of tokens  {bits[name, kind] / n:5.2f} bits/token  {bits[name, kind] / total_b:6.1%} of loss")
json.dump(out, open(Path("results") / (Path(path).name + "-breakdown.json"), "w"), indent=2)
