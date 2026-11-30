"""Step 1: functional layer matching with linear CKA."""
from __future__ import annotations

import numpy as np
import torch

from common.config import Config
from common.model_utils import encode_text, pad_batch, pad_id


@torch.no_grad()
def layer_representations(model, tok, texts, cfg: Config) -> list[torch.Tensor]:
    """Mean-pooled hidden state per prompt for every layer: list[n_layers] of (n, d)."""
    model.eval()
    reps = None
    for i in range(0, len(texts), cfg.eval_batch):
        seqs = [encode_text(tok, t)[: cfg.max_len] for t in texts[i : i + cfg.eval_batch]]
        ids, mask = pad_batch(seqs, pad_id(tok), cfg.device)
        hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[1:]
        m = mask.unsqueeze(-1).float()
        pooled = [((h.float() * m).sum(1) / m.sum(1)).cpu() for h in hs]
        reps = pooled if reps is None else [torch.cat([a, b]) for a, b in zip(reps, pooled)]
    return reps


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA via centred Gram matrices (works when n_samples << hidden dim)."""
    X, Y = X.double(), Y.double()
    K, L = X @ X.T, Y @ Y.T
    n = K.shape[0]
    H = torch.eye(n, dtype=K.dtype) - 1.0 / n
    Kc, Lc = H @ K @ H, H @ L @ H
    hsic = (Kc * Lc).sum()
    return float(hsic / (torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum()) + 1e-12))


def cka_matrix(reps_s, reps_t) -> np.ndarray:
    """(n_source_layers, n_target_layers) CKA matrix."""
    return np.array([[linear_cka(a, b) for b in reps_t] for a in reps_s])


def monotonic_match(C: np.ndarray, min_cka: float) -> dict[int, int]:
    """One-to-one, order-preserving, partial matching that maximises total CKA.
    Target layers whose best option is below `min_cka` stay unmatched."""
    nS, nT = C.shape
    dp = np.zeros((nT + 1, nS + 1))
    back = np.zeros((nT + 1, nS + 1), dtype=np.int8)  # 0 skip target, 1 skip source, 2 match
    for i in range(1, nT + 1):
        for j in range(0, nS + 1):
            best, arg = dp[i - 1, j], 0
            if j > 0 and dp[i, j - 1] > best:
                best, arg = dp[i, j - 1], 1
            if j > 0 and C[j - 1, i - 1] >= min_cka and dp[i - 1, j - 1] + C[j - 1, i - 1] > best:
                best, arg = dp[i - 1, j - 1] + C[j - 1, i - 1], 2
            dp[i, j], back[i, j] = best, arg
    match, i, j = {}, nT, nS
    while i > 0 and j >= 0:
        a = back[i, j]
        if a == 2:
            match[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif a == 1:
            j -= 1
        else:
            i -= 1
    return dict(sorted(match.items()))


def match_layers(source, tok_s, target, tok_t, probes, cfg: Config):
    """Runs both models on the probe texts and returns (CKA matrix, {target: source})."""
    C = cka_matrix(layer_representations(source, tok_s, probes, cfg),
                   layer_representations(target, tok_t, probes, cfg))
    return C, monotonic_match(C, cfg.min_cka)
