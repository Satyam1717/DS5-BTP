"""Tiny CPU demo: two random Llama-style models of different width/depth."""
from __future__ import annotations

import random

import torch

from common.config import Config
from common.data import ByteTokenizer
from common.model_utils import encode_text, pad_batch

from .pipeline import merge, save_run


def build_demo_models():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0); random.seed(0)
    mk = lambda h, i, n: LlamaForCausalLM(LlamaConfig(
        vocab_size=259, hidden_size=h, intermediate_size=i, num_hidden_layers=n,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256))
    source, target, tok = mk(96, 256, 6), mk(64, 192, 4), ByteTokenizer()
    math_pairs = [{"prompt": f"Q: {a}+{b}=", "answer": f" {a + b}"} for a in range(12) for b in range(4)]
    general = [{"prompt": "Fact:", "answer": f" the {w} is a word"} for w in
               ["sun", "moon", "river", "poem", "king", "city", "law", "song"] * 4]
    # give the 'source' some arithmetic skill so routing has something to transfer
    opt = torch.optim.AdamW(source.parameters(), lr=3e-3)
    for _ in range(60):
        b = random.sample(math_pairs, 16)
        ids, mask = pad_batch([encode_text(tok, p["prompt"] + p["answer"]) for p in b], 0, "cpu")
        loss = source(input_ids=ids, attention_mask=mask, labels=ids.masked_fill(mask == 0, -100)).loss
        opt.zero_grad(); loss.backward(); opt.step()
    return source, target, tok, math_pairs, general, mk


def demo_config() -> Config:
    return Config(device="cpu", cka_probes=32, min_cka=0.0, chunk_size=64, token_dim=8, latent_dim=32,
                  d_model=32, ae_epochs=2, vae_epochs=2, vae_batch=256, fisher_batches=2,
                  max_retention_drop=1.0, lambdas=(0.05, 0.1, 0.2, 0.3), art_dim=32)


def demo(out_dir: str = "demo_out"):
    source, target, tok, math_pairs, general, mk = build_demo_models()
    cfg = demo_config()
    for delta in ("proj", "fd"):
        cfg.delta = delta
        tgt = mk(64, 192, 4)
        tgt.load_state_dict(target.state_dict())
        print(f"\n=== demo: delta = {delta} ===")
        arts = {}
        _, report = merge(source, tok, tgt, tok, math_pairs, general, cfg, artifacts=arts)
        print("decision:", report["decision"])
    save_run(out_dir, report, arts)
    print(f"Saved the 'fd' run to {out_dir}/  (render: python visualize.py report --run {out_dir})")
