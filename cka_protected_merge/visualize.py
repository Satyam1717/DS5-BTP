"""
Figures for CKA + Protected Latent Interpolation and LS-Merge (PNGs + index.html gallery).

  python visualize.py demo    --out demo_figures
  python visualize.py report  --run runs/qwen_to_gemma_fd
  python visualize.py weights --model google/gemma-3-1b-it --model Qwen/Qwen2.5-7B --out figures
  python visualize.py results --csv examples/results_template.csv --out figures
  python visualize.py recon   --model google/gemma-3-1b-it --vae vae_gemma.pt --out figures
"""
import argparse
import copy
import os

import torch

from visualization import render_recon, render_report, render_results, render_weights, write_index

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_hf(name):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, device_map="cpu")


def _demo(out):
    from cka_protected.demo import build_demo_models, demo, demo_config
    from common.config import ROLES
    from lsmerge.vae import ChunkVAE, collect_training_chunks, train_vae

    run_dir = os.path.join(out, "run")
    demo(run_dir)
    made = render_report(run_dir, out)
    src, tgt, *_ = build_demo_models()
    render_weights([("source (6L, d=96)", src), ("target (4L, d=64)", tgt)], out, made)
    render_results(os.path.join(HERE, "examples", "results_template.csv"), out, made)
    cfg = demo_config()
    X, Wt, R = collect_training_chunks(tgt, ROLES, cfg)
    vae = train_vae(ChunkVAE.from_config(cfg), X, Wt, R, cfg, log=lambda *a: None)
    render_recon(copy.deepcopy(tgt), vae, cfg, out, made=made, label="demo target")
    write_index(out, made, "Demo — CKA + Protected Latent Interpolation")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report"); p.add_argument("--run", required=True); p.add_argument("--out")
    p.add_argument("--role", default=None)
    p = sub.add_parser("weights"); p.add_argument("--model", action="append", required=True)
    p.add_argument("--label", action="append"); p.add_argument("--out", default="figures")
    p = sub.add_parser("results"); p.add_argument("--csv", required=True); p.add_argument("--out", default="figures")
    p = sub.add_parser("recon"); p.add_argument("--model", required=True); p.add_argument("--vae", required=True)
    p.add_argument("--vae-impl", default="chunkvae", choices=["chunkvae", "official"])
    p.add_argument("--official-config", default=None)
    p.add_argument("--layer", type=int); p.add_argument("--role", default="q"); p.add_argument("--out", default="figures")
    p = sub.add_parser("demo"); p.add_argument("--out", default="demo_figures")
    a = ap.parse_args()

    if a.cmd == "report":
        out = a.out or os.path.join(a.run, "figures")
        write_index(out, render_report(a.run, out, a.role), f"Merge report — {a.run}")
    elif a.cmd == "weights":
        labels = a.label or [m.split("/")[-1] for m in a.model]
        write_index(a.out, render_weights([(l, _load_hf(m)) for l, m in zip(labels, a.model)], a.out), "Weight statistics")
    elif a.cmd == "results":
        write_index(a.out, render_results(a.csv, a.out), "Benchmark results")
    elif a.cmd == "recon":
        from common.config import Config
        from lsmerge.vae import ChunkVAE
        cfg = Config(device="cpu")
        if a.vae_impl == "official":
            from lsmerge.official_vae import default_official_config, load_official_vae
            codec = load_official_vae(a.official_config or default_official_config(), a.vae, "cpu")
            cfg.chunk_size, cfg.fixed_scale, cfg.chunk_batch = codec.chunk_size, codec.scale, 32
        else:
            codec = ChunkVAE.load(a.vae, "cpu"); cfg.chunk_size = codec.chunk_size
        made = render_recon(_load_hf(a.model), codec, cfg, a.out, a.layer, a.role, label=a.model.split("/")[-1])
        write_index(a.out, made, "VAE reconstruction")
    elif a.cmd == "demo":
        _demo(a.out)


if __name__ == "__main__":
    main()
