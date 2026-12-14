"""Training-free tokenizer transplant: Gemma 4 E2B body + Qwen vocabulary.

Reads the original checkpoint tensor-by-tensor (never instantiates the 10 GB model),
keeps the transformer body untouched, and rebuilds the three vocabulary-sized tables
(input embeddings, per-layer input embeddings, output head) so that row i belongs to
Qwen token i instead of Gemma token i.

    uv run python transplant.py --out models/gemma4-e2b-qwen3.5tok          # the transplant
    uv run python transplant.py --identity --out models/gemma4-e2b-text  # text-only original (baseline)
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import processors
from transformers import AutoTokenizer

from tokmap import GEMMA, QWEN, build_alignment

LM = "model.language_model."

# Gemma's turn structure, spelled with Qwen's special tokens. The body still expects
# the "model" role name and a leading BOS, so those are kept.
CHAT_TEMPLATE = (
    "{{- '<|endoftext|>' -}}"
    "{%- for m in messages -%}"
    "{%- set role = 'model' if m['role'] == 'assistant' else m['role'] -%}"
    "{{- '<|im_start|>' + role + '\n' + (m['content'] | trim) + '<|im_end|>\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>model\n' -}}{%- endif -%}"
)

REPO_ID = "rexmhall09/gemma-4-E2B-it-qwen3.5-tokenizer"
GITHUB_URL = "https://github.com/rexmhall09/gemma-4-E2B-it-qwen3.5-tokenizer"

MODEL_CARD = """---
license: apache-2.0
base_model: google/gemma-4-E2B-it
library_name: transformers
pipeline_tag: text-generation
---

# Gemma 4 E2B with the Qwen3.5 tokenizer

`google/gemma-4-E2B-it` (text part only), modified to use the tokenizer of `Qwen/Qwen3.5-2B`.
No training was done. It still chats, at a measurable quality cost. An experiment, not a product.

Modifications to the original Gemma weights: the vision and audio towers are removed, and the
input embeddings, per-layer input embeddings and output head are rebuilt for the Qwen3.5
vocabulary (the output head is no longer tied to the input embeddings). The transformer
layers are unchanged. The tokenizer is Qwen's, with a BOS, pad token and chat template set to
match Gemma. Both originals are Apache 2.0, and so is this.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("REPO_ID")
model = AutoModelForCausalLM.from_pretrained("REPO_ID", dtype="bfloat16")
ids = tok.apply_chat_template([{"role": "user", "content": "Why is the sky blue?"}],
                              add_generation_prompt=True, return_tensors="pt", return_dict=True)
print(tok.decode(model.generate(**ids, max_new_tokens=100)[0]))
```

Code and results: GITHUB_URL
"""


def pooled_rows(table: torch.Tensor, pieces: list[list[int]], mode: str, chunk: int = 4096) -> torch.Tensor:
    """Row i of the result = pooled Gemma rows listed in pieces[i] (zeros if empty)."""
    n, d = len(pieces), table.shape[1]
    out = torch.zeros(n, d, dtype=table.dtype)
    for start in range(0, n, chunk):
        block = pieces[start : start + chunk]
        if mode == "first":
            block = [p[:1] for p in block]
        elif mode == "last":
            block = [p[-1:] for p in block]
        flat = torch.tensor([g for p in block for g in p], dtype=torch.long)
        owner = torch.tensor([i for i, p in enumerate(block) for _ in p], dtype=torch.long)
        if len(flat) == 0:
            continue
        rows = table[flat].float()
        acc = torch.zeros(len(block), d).index_add_(0, owner, rows)
        count = torch.zeros(len(block)).index_add_(0, owner, torch.ones(len(flat))).clamp(min=1)
        pooled = acc / count[:, None]
        if mode == "meannorm":  # restore the typical row norm that averaging shrinks
            norm_acc = torch.zeros(len(block)).index_add_(0, owner, rows.norm(dim=1)) / count
            pooled = pooled * (norm_acc / pooled.norm(dim=1).clamp(min=1e-6))[:, None]
        out[start : start + chunk] = pooled.to(table.dtype)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--identity", action="store_true", help="keep Gemma's vocab; just extract the text-only model")
    ap.add_argument("--input-mode", default="mean", choices=["mean", "meannorm", "first", "last"])
    ap.add_argument("--output-mode", default="mean", choices=["mean", "first"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    src = hf_hub_download(GEMMA, "model.safetensors")
    cfg = json.load(open(hf_hub_download(GEMMA, "config.json")))["text_config"]
    cfg["architectures"] = ["Gemma4ForCausalLM"]
    gen = json.load(open(hf_hub_download(GEMMA, "generation_config.json")))
    g = AutoTokenizer.from_pretrained(GEMMA)

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(src, "pt") as f:
        for k in f.keys():
            if k.startswith(LM) and "embed_tokens" not in k:
                tensors["model." + k[len(LM) :]] = f.get_tensor(k)
        emb = f.get_tensor(LM + "embed_tokens.weight")
        if args.identity:
            tensors["model.embed_tokens.weight"] = emb
            tensors["model.embed_tokens_per_layer.weight"] = f.get_tensor(LM + "embed_tokens_per_layer.weight")
            g.save_pretrained(out)
        else:
            q = AutoTokenizer.from_pretrained(QWEN)
            a = build_alignment(g, q)
            print("alignment:", dict(collections.Counter(a.kind)))
            unmapped = torch.tensor([k == "unmapped" for k in a.kind])

            e_in = pooled_rows(emb, a.pieces, args.input_mode)
            e_in[unmapped] = emb.float().mean(0).to(emb.dtype)  # harmless "average token"
            out_pieces = [[a.special_out[i]] if i in a.special_out else p for i, p in enumerate(a.pieces)]
            first_ok = [p[:1] if a.kind[i] == "multi" and args.output_mode == "first" else p for i, p in enumerate(out_pieces)]
            e_out = pooled_rows(emb, first_ok, "mean")
            # Rows we cannot align get the average output row, i.e. an "average-likelihood token".
            # A zero row would be worse: logit 0 beats every real token whenever all real logits
            # are negative.
            exact = torch.tensor([k == "exact" for k in a.kind])
            e_out[unmapped] = e_out[exact].float().mean(0).to(emb.dtype)
            del emb
            pl = f.get_tensor(LM + "embed_tokens_per_layer.weight")
            e_pl = pooled_rows(pl, a.pieces, args.input_mode)
            e_pl[unmapped] = pl[:4096].float().mean(0).to(pl.dtype)
            del pl

            tensors["model.embed_tokens.weight"] = e_in
            tensors["model.embed_tokens_per_layer.weight"] = e_pl
            tensors["lm_head.weight"] = e_out
            eot, im_end, pad = (q.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_end|>", "<|fim_pad|>"))
            cfg.update(
                vocab_size=len(q), vocab_size_per_layer_input=len(q), tie_word_embeddings=False,
                bos_token_id=eot, eos_token_id=[eot, im_end], pad_token_id=pad,
            )
            gen.update(bos_token_id=eot, eos_token_id=[eot, im_end, q.convert_tokens_to_ids("<tool_response>")], pad_token_id=pad)
            # Make the tokenizer agree with the model: Gemma needs a BOS on every input,
            # left padding for batched generation, and has half Qwen's context length.
            q.bos_token, q.pad_token, q.padding_side = "<|endoftext|>", "<|fim_pad|>", "left"
            q.model_max_length = cfg["max_position_embeddings"]
            bt = q.backend_tokenizer
            add_bos = processors.TemplateProcessing(
                single="<|endoftext|> $A", pair="<|endoftext|> $A $B", special_tokens=[("<|endoftext|>", eot)]
            )
            bt.post_processor = processors.Sequence([bt.post_processor, add_bos]) if bt.post_processor else add_bos
            q.chat_template = CHAT_TEMPLATE
            shutil.copy(Path(__file__).parent / "LICENSE", out / "LICENSE")
            (out / "README.md").write_text(MODEL_CARD.replace("REPO_ID", REPO_ID).replace("GITHUB_URL", GITHUB_URL))
            q.save_pretrained(out)
            tc = json.load(open(out / "tokenizer_config.json"))  # padding_side is not persisted by save_pretrained
            tc["padding_side"] = "left"
            json.dump(tc, open(out / "tokenizer_config.json", "w"), indent=2, ensure_ascii=False)
            json.dump(
                {"kind": a.kind, "n_pieces": [len(p) for p in a.pieces], "input_mode": args.input_mode, "output_mode": args.output_mode},
                open(out / "alignment.json", "w"),
            )

    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    json.dump(gen, open(out / "generation_config.json", "w"), indent=2)
    n = sum(t.numel() for t in tensors.values())
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    print(f"wrote {out}  ({n / 1e9:.2f}B params, {(out / 'model.safetensors').stat().st_size / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
