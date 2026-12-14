"""Ask a transplanted model one question.

uv run python chat.py "Why is the sky blue?" [--model models/gemma4-e2b-qwen3.5tok]
"""

import argparse

from evaluate import chat, load

ap = argparse.ArgumentParser()
ap.add_argument("prompt")
ap.add_argument("--model", default="models/gemma4-e2b-qwen3.5tok")
ap.add_argument("--max-new-tokens", type=int, default=200)
args = ap.parse_args()
model, tok = load(args.model)
ids = tok.apply_chat_template([{"role": "user", "content": args.prompt}], add_generation_prompt=True)
ids = ids["input_ids"] if not isinstance(ids, list) else ids
print("prompt as Qwen tokens:", tok.convert_ids_to_tokens(ids)[:12], "...")
print(chat(model, tok, args.prompt, args.max_new_tokens))
