"""
Smoke tests for every package. Run from this folder (cka_protected_merge/):

    python -m pytest tests -q        # or simply: python tests/test_smoke.py
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cka_protected.cka import linear_cka, monotonic_match  # noqa: E402
from cka_protected.delta_filters import fisher_damped, nullspace_projection, trim_topk  # noqa: E402
from cka_protected.demo import build_demo_models, demo_config  # noqa: E402
from cka_protected.guarded_merge import decoded_update  # noqa: E402
from cka_protected.pipeline import merge  # noqa: E402
from common.config import ROLES  # noqa: E402
from common.model_utils import get_weight  # noqa: E402
from lsmerge import (ChunkVAE, collect_training_chunks, encode_matrix, gaussian_barycenter, gaussian_ot,  # noqa: E402
                     heterogeneous_merge, homogeneous_merge, load_official_vae, nmodel_heterogeneous_merge,
                     reconstruct_model, self_merge, to_chunks, train_vae, vae_encode)
from lsmerge.chunking import from_chunks  # noqa: E402
from lsmerge.vae import freeze  # noqa: E402

_CACHE = {}


def _models_and_vaes():
    if not _CACHE:
        src, tgt, tok, mp, gp, mk = build_demo_models()
        cfg = demo_config()
        vaes = []
        for m in (src, tgt):
            X, W, R = collect_training_chunks(m, ROLES, cfg)
            vaes.append(freeze(train_vae(ChunkVAE.from_config(cfg), X, W, R, cfg, log=lambda *a: None)))
        _CACHE.update(src=src, tgt=tgt, tok=tok, mp=mp, gp=gp, cfg=cfg, vs=vaes[0], vt=vaes[1])
    return _CACHE


# ---- cka_protected -------------------------------------------------------------------
def test_monotonic_match_skips_weak_layers():
    C = np.array([[.9, .1, .1], [.2, .8, .1], [.1, .3, .2], [.1, .1, .7]])
    assert monotonic_match(C, 0.3) == {0: 0, 1: 1, 2: 3}


def test_cka_is_rotation_invariant():
    X = torch.randn(50, 20); Q, _ = torch.linalg.qr(torch.randn(20, 20))
    assert abs(linear_cka(X, X) - 1) < 1e-6 and abs(linear_cka(X, X @ Q) - 1) < 1e-6


def test_delta_filters():
    tau = torch.randn(100, 16)
    assert abs((trim_topk(tau, .2) != 0).float().mean().item() - 0.2) < 0.01
    F = torch.rand(100, 16)
    assert fisher_damped(tau, F, 1.0, 1.0).abs().le(tau.abs() + 1e-6).all()   # damping only shrinks
    G = torch.randn(4, 100, 16)
    assert (G.reshape(4, -1) @ nullspace_projection(tau, G, 4).flatten()).abs().max() < 1e-3


def test_residual_decoding_is_exact_at_zero():
    c = _models_and_vaes(); cfg = c["cfg"]
    W = get_weight(c["tgt"], 0, "q"); x, meta = to_chunks(W, cfg.chunk_size)
    z = vae_encode(c["vt"], x, "q", cfg)
    assert decoded_update(c["vt"], z, torch.randn_like(z), 0.0, meta, "q", cfg).abs().max() == 0


def test_pipeline_runs_end_to_end():
    c = _models_and_vaes(); arts = {}
    _, rep = merge(c["src"], c["tok"], copy.deepcopy(c["tgt"]), c["tok"], c["mp"], c["gp"], c["cfg"],
                   vae_s=c["vs"], vae_t=c["vt"], log=lambda *a: None, artifacts=arts)
    assert rep["decision"] and "lambda_search" in rep and len(arts) == 28


def test_random_control_matches_norm():
    from cka_protected.delta_filters import random_control
    ref = torch.randn(50, 8) * 3
    r = random_control(ref, seed=1)
    assert abs(r.norm() - ref.norm()) < 1e-4 and torch.corrcoef(torch.stack([r.flatten(), ref.flatten()]))[0, 1].abs() < 0.3


def test_gradient_flags_restored():
    from cka_protected.fisher import layer_gradients
    c = _models_and_vaes(); tgt = copy.deepcopy(c["tgt"])
    before = [p.requires_grad for p in tgt.parameters()]
    layer_gradients(tgt, c["tok"], ["Fact: the sun is a word"] * 4, [(0, "q")], c["cfg"])
    assert [p.requires_grad for p in tgt.parameters()] == before


def test_random_delta_pipeline():
    c = _models_and_vaes(); cfg = copy.copy(c["cfg"]); cfg.delta = "random"
    _, rep = merge(c["src"], c["tok"], copy.deepcopy(c["tgt"]), c["tok"], c["mp"], c["gp"], cfg,
                   vae_s=c["vs"], vae_t=c["vt"], log=lambda *a: None)
    assert "lambda_search" in rep


# ---- lsmerge ---------------------------------------------------------------------------
def test_chunk_roundtrip():
    W = torch.randn(37, 53); x, meta = to_chunks(W, 64)
    assert (from_chunks(x, meta) - W).abs().max() < 1e-5


def test_gaussian_ot_matches_moments():
    Zs = torch.randn(4000, 8) @ torch.randn(8, 8) + 3; Zt = torch.randn(4000, 8) @ torch.randn(8, 8) - 1
    M = gaussian_ot(Zs, Zt, 0.0)
    assert (M.mean(0) - Zt.mean(0)).abs().max() < 1e-3
    assert ((torch.cov(M.T) - torch.cov(Zt.T)).abs().max() / torch.cov(Zt.T).abs().max()) < 1e-3


def test_barycenter_mean():
    m, _ = gaussian_barycenter([torch.randn(2000, 4) + 2, torch.randn(2000, 4) - 2])
    assert m.abs().max() < 0.15


def test_lsmerge_merges():
    c = _models_and_vaes(); cfg = c["cfg"]; src, tgt, vs, vt = c["src"], c["tgt"], c["vs"], c["vt"]
    t0 = heterogeneous_merge(vs, vt, src, copy.deepcopy(tgt), cfg, lam=0.0)
    assert max((get_weight(t0, l, r) - get_weight(tgt, l, r)).abs().max().item() for l in range(4) for r in ROLES) < 1e-6
    heterogeneous_merge(vs, vt, src, copy.deepcopy(tgt), cfg, lam=0.2)
    self_merge(vt, copy.deepcopy(tgt), cfg, n_samples=2)
    for method in ("soup", "lerp", "slerp", "task_arithmetic"):
        homogeneous_merge(vt, [copy.deepcopy(tgt), copy.deepcopy(tgt), copy.deepcopy(tgt)], cfg, method=method)
    nmodel_heterogeneous_merge([vs, vt], [src, copy.deepcopy(tgt)], 1, cfg)
    assert "L0_q" in reconstruct_model(vt, copy.deepcopy(tgt), cfg)


def test_official_vae_adapter():
    from lsmerge.official_vae import find_official_dir
    try:
        find_official_dir()
    except FileNotFoundError:
        print("  (skipped: official LS-Merge code not found next to this folder)")
        return
    yaml_text = """model:
  params:
    embed_dim: 64
    flat_dim: 64
    use_vae: True
    learning_rate: 1.0e-4
    mean_pooling: null
    enconfig: {length: 1024, n_layers: 1, chunk_size: 64, embed_dim: 64, latent_dim: 32, n_heads: 4, rope_base: 10000, conv: False, flatten: True}
    deconfig: {length: 1024, n_layers: 1, chunk_size: 64, embed_dim: 64, latent_dim: 32, n_heads: 4, rope_base: 10000, conv: False, flatten: True}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(yaml_text)
    codec = load_official_vae(f.name, None, "cpu")
    assert codec.chunk_size == 1024 and codec.latent_shape == (16, 32)
    c = _models_and_vaes(); cfg = copy.copy(c["cfg"])
    cfg.chunk_size, cfg.fixed_scale, cfg.ot_group, cfg.chunk_batch = 1024, 0.025, 32, 16
    assert encode_matrix(codec, get_weight(c["tgt"], 0, "gate"), "gate", cfg)["mu"].shape[1] == 512
    heterogeneous_merge(codec, codec, c["src"], copy.deepcopy(c["tgt"]), cfg, lam=0.1)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
