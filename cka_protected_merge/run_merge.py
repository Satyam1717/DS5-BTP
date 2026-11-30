"""
Run CKA + Protected Latent Interpolation (built on LS-Merge).

  python run_merge.py --demo                      # tiny CPU smoke test, writes demo_out/
  python run_merge.py --source Qwen/Qwen2.5-7B --target google/gemma-3-1b-it \\
      --transfer-data examples/transfer_math.jsonl --retain-data examples/retain_general.jsonl \\
      --delta fd --out runs/qwen_to_gemma_fd
  # control: random vector with the same size as the filtered delta
  python run_merge.py ... --delta random --out runs/qwen_to_gemma_random
  # with the official LS-Merge VAE checkpoints (../external/ls-merge/train_tf_vae.py):
  python run_merge.py --vae-impl official --vae-source qwen_vae.pt --vae-target gemma_vae.pt ...
"""
import argparse

import torch

from cka_protected.demo import demo
from cka_protected.pipeline import merge, save_run
from common.config import Config
from common.data import load_pairs
from lsmerge.vae import ChunkVAE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--source"); ap.add_argument("--target")
    ap.add_argument("--transfer-data"); ap.add_argument("--retain-data")
    ap.add_argument("--vae-impl", default="chunkvae", choices=["chunkvae", "official"],
                    help="chunkvae: lsmerge/vae.py; official: AutoencoderKL from ../external/ls-merge")
    ap.add_argument("--official-config", default=None)
    ap.add_argument("--vae-source"); ap.add_argument("--vae-target")
    ap.add_argument("--delta", default="fd", choices=["fd", "proj", "raw", "random"],
                    help="fd: new delta (default); proj: old projection; raw: no filter; random: control")
    ap.add_argument("--trim-k", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3])
    ap.add_argument("--min-cka", type=float, default=0.3)
    ap.add_argument("--chunk-batch", type=int, default=None)
    ap.add_argument("--out", default="merged_model")
    args = ap.parse_args()
    if args.demo:
        return demo()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = Config(delta=args.delta, trim_k=args.trim_k, alpha=args.alpha, lambdas=tuple(args.lambdas),
                 min_cka=args.min_cka)
    if args.vae_impl == "official":
        from lsmerge.official_vae import default_official_config, load_official_vae
        args.official_config = args.official_config or default_official_config()
        assert args.vae_source and args.vae_target, "--vae-impl official needs both checkpoints"
        vae_s = load_official_vae(args.official_config, args.vae_source, cfg.device)
        vae_t = load_official_vae(args.official_config, args.vae_target, cfg.device)
        cfg.chunk_size, cfg.fixed_scale = vae_t.chunk_size, vae_t.scale
        cfg.ot_group, cfg.chunk_batch = vae_t.token_latent_dim, 32
    else:
        vae_s = ChunkVAE.load(args.vae_source, cfg.device) if args.vae_source else None
        vae_t = ChunkVAE.load(args.vae_target, cfg.device) if args.vae_target else None
    if args.chunk_batch:
        cfg.chunk_batch = args.chunk_batch

    load = lambda n: AutoModelForCausalLM.from_pretrained(n, torch_dtype=torch.bfloat16).to(cfg.device)
    source, target = load(args.source), load(args.target)
    tok_s, tok_t = AutoTokenizer.from_pretrained(args.source), AutoTokenizer.from_pretrained(args.target)
    arts = {}
    merged, report = merge(source, tok_s, target, tok_t, load_pairs(args.transfer_data),
                           load_pairs(args.retain_data), cfg, vae_s, vae_t, artifacts=arts)
    merged.save_pretrained(args.out); tok_t.save_pretrained(args.out)
    save_run(args.out, report, arts)
    print("decision:", report["decision"])


if __name__ == "__main__":
    main()
