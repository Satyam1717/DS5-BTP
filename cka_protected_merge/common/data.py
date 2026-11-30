"""Dataset loading / splitting and a tiny tokenizer for the demo."""
from __future__ import annotations

import json
import random


def load_pairs(path: str) -> list[dict]:
    """JSONL with {"prompt", "answer"} (or {"text"}, used as an answer with empty prompt)."""
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out.append({"prompt": d.get("prompt", ""), "answer": d.get("answer", d.get("text", ""))})
    return out


def split_pairs(pairs, frac: float, seed: int):
    """Shuffle and split into (fit, held-out) with `frac` held out."""
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    k = int(len(pairs) * (1 - frac))
    return pairs[:k], pairs[k:]


def texts_of(pairs) -> list[str]:
    return [p["prompt"] + " " + p["answer"] for p in pairs]


class ByteTokenizer:
    """Minimal tokenizer for the demo (bytes + BOS/EOS)."""
    pad_token_id, eos_token_id, bos_token_id = 0, 1, 2

    def __call__(self, text, add_special_tokens=True):
        ids = [b + 3 for b in text.encode("utf-8")]
        return {"input_ids": ([self.bos_token_id] if add_special_tokens else []) + ids}
