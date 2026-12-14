"""Build the Qwen-token -> Gemma-token alignment used for the embedding transplant.

For every id in the Qwen vocabulary we work out which Gemma token(s) spell the
same text. That alignment is all the "knowledge" the training-free transplant has.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

from transformers import AutoTokenizer

GEMMA = "google/gemma-4-E2B-it"
QWEN = "Qwen/Qwen3.5-2B"  # the 248k vocab shared by Qwen3.5 / 3.6 / 3.8

# Qwen special token -> (Gemma token feeding the INPUT row, Gemma token feeding the OUTPUT row)
# Qwen has no BOS, Gemma needs one. <|endoftext|> plays both roles GPT-2 style:
# reading it looks like <bos>, emitting it means <eos>.
SPECIAL_MAP = {
    "<|endoftext|>": ("<bos>", "<eos>"),
    "<|im_start|>": ("<|turn>", "<|turn>"),
    "<|im_end|>": ("<turn|>", "<turn|>"),
    "<tool_call>": ("<|tool_call>", "<|tool_call>"),
    "</tool_call>": ("<tool_call|>", "<tool_call|>"),
    "<tool_response>": ("<|tool_response>", "<|tool_response>"),
    "</tool_response>": ("<tool_response|>", "<tool_response|>"),
    "<think>": ("<|channel>", "<|channel>"),
    "</think>": ("<channel|>", "<channel|>"),
    "<|image_pad|>": ("<|image|>", "<|image|>"),
    "<|vision_start|>": ("<|image>", "<|image>"),
    "<|vision_end|>": ("<image|>", "<image|>"),
    "<|fim_pad|>": ("<pad>", "<pad>"),  # dedicated pad token, so <|endoftext|> is not BOS, EOS and PAD at once
}


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte <-> printable-char table (Qwen's BPE is byte-level)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


@dataclass
class Alignment:
    pieces: list[list[int]]  # per Qwen id: Gemma ids spelling the same text ([] = no alignment)
    kind: list[str]  # "exact" | "multi" | "special" | "bytes" | "unmapped"
    special_out: dict[int, int]  # Qwen id -> Gemma id for the output row, where it differs
    qwen_bytes: list[bytes | None]


def build_alignment(gemma_tok=None, qwen_tok=None) -> Alignment:
    g = gemma_tok or AutoTokenizer.from_pretrained(GEMMA)
    q = qwen_tok or AutoTokenizer.from_pretrained(QWEN)
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    n = len(q)
    pieces: list[list[int]] = [[] for _ in range(n)]
    kind = ["unmapped"] * n
    qbytes: list[bytes | None] = [None] * n
    special_out: dict[int, int] = {}

    added = q.get_added_vocab()
    for tok, qid in added.items():
        if tok in SPECIAL_MAP:
            gin, gout = SPECIAL_MAP[tok]
            pieces[qid] = [g.convert_tokens_to_ids(gin)]
            special_out[qid] = g.convert_tokens_to_ids(gout)
            kind[qid] = "special"
        else:  # unused-by-us Qwen specials: spell them out so the row is at least sane
            pieces[qid] = g(tok, add_special_tokens=False)["input_ids"]
            kind[qid] = "multi"

    regular = [i for i in range(n) if i not in set(added.values())]
    toks = q.convert_ids_to_tokens(regular)
    valid_ids, valid_strs, partial = [], [], []
    for qid, t in zip(regular, toks):
        b = bytes(u2b[c] for c in t)
        qbytes[qid] = b
        try:
            valid_strs.append(b.decode("utf-8"))
            valid_ids.append(qid)
        except UnicodeDecodeError:
            partial.append(qid)

    enc = g(valid_strs, add_special_tokens=False)["input_ids"]
    for qid, s, e in zip(valid_ids, valid_strs, enc):
        if g.decode(e) != s:  # Gemma normalised the text away; treat as unaligned
            continue
        pieces[qid] = e
        kind[qid] = "exact" if len(e) == 1 else "multi"

    # Partial UTF-8 byte sequences (fragments of rare characters): Gemma has a byte-fallback
    # token <0xXX> for every byte, so spell the fragment with those.
    for qid in partial:
        pieces[qid] = [g.convert_tokens_to_ids(f"<0x{x:02X}>") for x in qbytes[qid]]
        kind[qid] = "bytes"
    return Alignment(pieces, kind, special_out, qbytes)


if __name__ == "__main__":
    a = build_alignment()
    c = collections.Counter(a.kind)
    print("alignment kinds:", dict(c))
    h = collections.Counter(min(len(p), 6) for p, k in zip(a.pieces, a.kind) if k in ("exact", "multi"))
    print("gemma pieces per qwen token (6 = 6+):", sorted(h.items()))
