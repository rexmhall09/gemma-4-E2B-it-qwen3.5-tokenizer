# Gemma 4 E2B with the Qwen3.5 tokenizer

I was curious how hard it is to change an LLM's tokenizer, so I prompted Claude to try it.
It converted `google/gemma-4-E2B-it` to use the Qwen3.5 tokenizer with no training.
It looks like models are convertible: the result still chats correctly, at a measurable quality cost.

Weights: https://huggingface.co/rexmhall09/gemma-4-E2B-it-qwen3.5-tokenizer

## Results

Bits per byte of text, lower is better. Measured on an M2 MacBook.

| Model | Wikipedia | Python | News |
|---|---|---|---|
| Original Gemma 4 E2B (text only) | 1.898 | 1.212 | 1.886 |
| With the Qwen3.5 tokenizer | 2.044 | 2.120 | 2.183 |

On five test prompts its answers match the original's closely (see `results/`; answers are cut at 80 tokens, so the code prompt stops before any code). Longer answers can show small glitches.

## How it works

Only the vocabulary tables change (input embeddings, per-layer input embeddings, output head).
The transformer layers are untouched.

- 139,621 Qwen tokens (56%) are also a single Gemma token: the row is copied.
- About 107,500 split into several Gemma tokens: their rows are averaged.
- 944 are partial UTF-8 byte sequences: they use Gemma's byte tokens.
- 13 special tokens are mapped by role, e.g. `<|im_start|>` takes Gemma's `<|turn>` row.

## Limits

- Text only. The vision and audio towers are dropped.
- No training was done. Tested only on English prose, Python and five chat prompts.

## Run it

```sh
uv sync
uv run python transplant.py --out models/gemma4-e2b-qwen3.5tok
uv run python chat.py "Why is the sky blue?"

# reproduce the table
uv run python transplant.py --identity --out models/gemma4-e2b-text
uv run python evaluate.py models/gemma4-e2b-text models/gemma4-e2b-qwen3.5tok
```

Apache 2.0, like Gemma 4 and Qwen3.5.
