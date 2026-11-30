"""merge(): runs routing -> CKA matching -> VAEs -> task vectors -> filtering -> guarded merge."""
from __future__ import annotations

import json
import os
from dataclasses import asdict

import numpy as np
import torch

from common.config import Config
from common.data import split_pairs, texts_of
from common.model_utils import get_layers, has_role
from lsmerge.vae import ChunkVAE, collect_training_chunks, freeze, input_activation_scales, train_vae

from .cka import match_layers
from .delta_filters import filter_task_vectors
from .guarded_merge import WeightPatcher, guarded_lambda_search
from .routing import routing_check
from .task_vector import build_task_vectors


def prepare_vaes(source, tok_s, target, tok_t, roles, texts, cfg: Config, vae_s=None, vae_t=None, log=print):
    """Use the given codecs, or train one LS-Merge chunk VAE per model. Both are frozen."""
    out = []
    for name, model, tok, vae in (("source", source, tok_s, vae_s), ("target", target, tok_t, vae_t)):
        if vae is None:
            log(f"Training {name} VAE ...")
            scales = input_activation_scales(model, tok, texts, range(len(get_layers(model))), roles, cfg)
            X, Wt, R = collect_training_chunks(model, roles, cfg, scales)
            vae = train_vae(ChunkVAE.from_config(cfg), X, Wt, R, cfg, log)
        out.append(freeze(vae.to(cfg.device)))
    assert out[0].latent_dim == out[1].latent_dim, "LS-Merge needs matched latent dimensionality"
    return out


def merge(source, tok_s, target, tok_t, transfer_pairs, retain_pairs, cfg: Config,
          vae_s=None, vae_t=None, log=print, artifacts: dict = None):
    """Full method. Returns (target model, merged or unchanged, report dict).
    Pass an empty dict as `artifacts` to collect arrays for the visualisations."""
    torch.manual_seed(cfg.seed)
    report = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()}}
    tr_fit, tr_held = split_pairs(transfer_pairs, cfg.heldout_frac, cfg.seed)
    re_fit, re_held = split_pairs(retain_pairs, cfg.heldout_frac, cfg.seed + 1)
    roles = [r for r in cfg.roles if has_role(source, r) and has_role(target, r)]

    ok, report["routing"] = routing_check(source, tok_s, target, tok_t, tr_fit, cfg, log)
    if not ok:
        log("Source is not better on the transfer fit split -> keeping the target unchanged.")
        report["decision"] = "no_transfer"
        return target, report

    C, matches = match_layers(source, tok_s, target, tok_t, texts_of(tr_fit + re_fit)[: cfg.cka_probes], cfg)
    report["cka_matrix"] = C.round(4).tolist()
    report["matches"] = {t: {"source_layer": s, "cka": round(float(C[s, t]), 4)} for t, s in matches.items()}
    log(f"CKA matched {len(matches)}/{C.shape[1]} target layers: {matches}")
    if not matches:
        report["decision"] = "no_matched_layers"
        return target, report

    vae_s, vae_t = prepare_vaes(source, tok_s, target, tok_t, roles, texts_of(re_fit)[: cfg.cka_probes],
                                cfg, vae_s, vae_t, log)
    store = build_task_vectors(source, target, vae_s, vae_t, matches, roles, cfg, artifacts)
    log(f"Built task vectors for {len(store)} (layer, role) pairs")
    filter_task_vectors(target, tok_t, vae_t, store, matches, roles, texts_of(re_fit), cfg, artifacts)
    log(f"Filtered deltas with '{cfg.delta}'")

    patcher = WeightPatcher(target, vae_t, store, cfg)
    report.update(guarded_lambda_search(target, tok_t, patcher, {"tr_fit": tr_fit, "re_fit": re_fit,
                                         "tr_held": tr_held, "re_held": re_held}, cfg, log))
    return target, report


def save_run(out_dir: str, report: dict, artifacts: dict = None):
    """Writes merge_report.json (+ artifacts.npz for the visualisations)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "merge_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    if artifacts:
        flat = {f"{k}/{kk}": np.asarray(v) for k, d in artifacts.items() for kk, v in d.items()}
        np.savez_compressed(os.path.join(out_dir, "artifacts.npz"), **flat)
