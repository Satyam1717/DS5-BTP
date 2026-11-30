"""Tokenizer-independent scoring used for routing and the guards."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import Config
from .model_utils import encode_text, pad_batch, pad_id


@torch.no_grad()
def nll_per_char(model, tok, pairs, cfg: Config) -> float:
    """Answer-only NLL normalised by answer length in characters, so models with
    different tokenizers are comparable. Replace with an accuracy metric if preferred."""
    model.eval()
    tot, chars = 0.0, 0
    for i in range(0, len(pairs), cfg.eval_batch):
        batch = pairs[i : i + cfg.eval_batch]
        seqs, starts = [], []
        for p in batch:
            pi = encode_text(tok, p["prompt"]) if p["prompt"] else encode_text(tok, "", True)[:1]
            ai = encode_text(tok, p["answer"], special=False)
            seqs.append((pi + ai)[: cfg.max_len]); starts.append(len(pi))
        ids, mask = pad_batch(seqs, pad_id(tok), cfg.device)
        labels = ids.clone()
        for j, s in enumerate(starts):
            labels[j, :s] = -100
        labels[mask == 0] = -100
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
                              ignore_index=-100, reduction="sum")
        tot += nll.item(); chars += sum(len(p["answer"]) for p in batch)
    return tot / max(chars, 1)
