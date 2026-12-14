"""Score a model directory: bits-per-byte on held-out text + a few greedy chat answers.

Bits-per-byte (total next-token loss / UTF-8 bytes of the text) is the fair metric
here: per-token perplexity is not comparable across two different tokenizers.

    uv run python evaluate.py models/gemma4-e2b-text models/gemma4-e2b-qwen3.5tok
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain why the sky is blue in two sentences.",
    "Translate to Spanish: The weather is beautiful today.",
    "What is 17 * 23? Show your work briefly.",
]


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def eval_segments(n_wiki: int = 60, n_code: int = 20, seg_chars: int = 1200) -> dict[str, list[str]]:
    """Fixed character-level segments, so every tokenizer is scored on identical text."""
    wiki = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    wiki = wiki[20_000:]  # skip into the split a bit
    out = {"wikitext": [wiki[i * seg_chars : (i + 1) * seg_chars] for i in range(n_wiki)]}
    code = "\n".join(Path(p).read_text() for p in sorted(Path(torch.__file__).parent.glob("nn/modules/[a-d]*.py")))
    out["python"] = [code[i * seg_chars : (i + 1) * seg_chars] for i in range(n_code)]
    news = "\n".join(load_dataset("fancyzhx/ag_news", split="test")["text"][:400])
    out["news"] = [news[i * seg_chars : (i + 1) * seg_chars] for i in range(30)]
    return out


@torch.no_grad()
def bits_per_byte(model, tok, segments: list[str], bos_id: int, batch: int = 2) -> dict:
    dev = model.device
    nll, nbytes, ntok = 0.0, 0, 0
    for i in range(0, len(segments), batch):
        segs = segments[i : i + batch]
        ids = [[bos_id] + tok(s, add_special_tokens=False)["input_ids"] for s in segs]
        width = max(map(len, ids))
        x = torch.full((len(ids), width), bos_id, dtype=torch.long)
        mask = torch.zeros((len(ids), width), dtype=torch.bool)
        for r, row in enumerate(ids):
            x[r, : len(row)] = torch.tensor(row)
            mask[r, : len(row)] = True
        x, mask = x.to(dev), mask.to(dev)
        logits = model(input_ids=x, attention_mask=mask).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")
        nll += (loss * mask[:, 1:]).sum().item()
        ntok += int(mask[:, 1:].sum())
        nbytes += sum(len(s.encode()) for s in segs)
        del logits, loss
        if dev.type == "mps":  # the MPS allocator hoards a buffer per new shape; give it back
            torch.mps.empty_cache()
    return {"bits_per_byte": nll / math.log(2) / nbytes, "tokens": ntok, "bytes": nbytes, "ppl_per_token": math.exp(nll / ntok)}


@torch.no_grad()
def chat(model, tok, prompt: str, max_new_tokens: int = 80) -> str:
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = {k: v.to(model.device) for k, v in ids.items()}
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0)
    return tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()


class CpuTable(torch.nn.Module):
    """Keeps the huge per-layer embedding table memory-mapped on the CPU and only ships
    the looked-up rows to the GPU. Without this a 16 GB Mac swaps itself to death."""

    def __init__(self, table: torch.nn.Module):
        super().__init__()
        object.__setattr__(self, "table", table)  # hidden from .to() / .parameters()

    def forward(self, input_ids):
        return self.table(input_ids.cpu()).to(input_ids.device)


def load(path: str, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)  # safetensors -> mmap, nothing read yet
    model.model.embed_tokens_per_layer = CpuTable(model.model.embed_tokens_per_layer)
    return model.to(device()).eval(), tok


def evaluate(path: str, do_chat: bool = True) -> dict:
    model, tok = load(path)
    bos = model.config.bos_token_id
    res: dict = {"model": path, "params_B": (sum(p.numel() for p in model.parameters()) + model.model.embed_tokens_per_layer.table.weight.numel()) / 1e9}
    t = time.time()
    for name, segs in eval_segments().items():
        res[name] = bits_per_byte(model, tok, segs, bos)
        print(f"  {name:9s} {res[name]['bits_per_byte']:.3f} bits/byte   ({res[name]['tokens']} tokens)")
    res["eval_seconds"] = time.time() - t
    if do_chat:
        res["chat"] = {}
        for p in PROMPTS:
            res["chat"][p] = chat(model, tok, p)
            print(f"  Q: {p}\n  A: {res['chat'][p]!r}")
    del model
    if device() == "mps":
        torch.mps.empty_cache()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--no-chat", action="store_true")
    args = ap.parse_args()
    Path("results").mkdir(exist_ok=True)
    for m in args.models:
        print(f"== {m}")
        r = evaluate(m, not args.no_chat)
        json.dump(r, open(Path("results") / (Path(m).name + ".json"), "w"), indent=2, ensure_ascii=False)
