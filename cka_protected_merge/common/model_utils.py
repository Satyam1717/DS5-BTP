"""Access to decoder layers / projection weights and tokenisation helpers."""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import ROLES


def get_layers(model):
    for path in ("model.layers", "model.language_model.layers", "transformer.h"):
        obj = model
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    raise ValueError("Could not find decoder layers on this model")


def get_module(model, layer: int, role: str) -> nn.Module:
    obj = get_layers(model)[layer]
    for a in ROLES[role].split("."):
        obj = getattr(obj, a)
    return obj


def get_weight(model, layer: int, role: str) -> nn.Parameter:
    return get_module(model, layer, role).weight


def has_role(model, role: str) -> bool:
    try:
        get_weight(model, 0, role)
        return True
    except AttributeError:
        return False


def encode_text(tok, text: str, special: bool = True) -> list[int]:
    return list(tok(text, add_special_tokens=special)["input_ids"])


def pad_id(tok) -> int:
    for a in ("pad_token_id", "eos_token_id"):
        v = getattr(tok, a, None)
        if v is not None:
            return v
    return 0


def pad_batch(seqs: list[list[int]], pid: int, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pid, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device)
