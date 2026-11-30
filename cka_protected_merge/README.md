# CKA + Protected Latent Interpolation

*Satyam Jha (B23CS1066) · DS5-BTP · branch `feature/cka-protected-interpolation`*

Transfers a specialist skill from a source LLM into a target LLM of a different architecture
(e.g. math from **Qwen2.5-7B** into **Gemma-3-1B-it**), built on **LS-Merge** (ICLR 2026).
The target keeps its own architecture and tokenizer.

## Layout

```
cka_protected_merge/              (this folder; the official LS-Merge code is used from ../external/ls-merge)
├── run_merge.py                 CLI: run the method (or --demo)
├── visualize.py                 CLI: report / weights / results / recon / demo figures
├── requirements.txt
│
├── common/                      shared by everything
│   ├── config.py                Config, ROLES, ROLE_ID, ChunkMeta
│   ├── model_utils.py           get_layers, get_module, get_weight, has_role, encode_text, pad_batch, pad_id
│   ├── data.py                  load_pairs, split_pairs, texts_of, ByteTokenizer (demo)
│   └── evaluation.py            nll_per_char (tokenizer-independent score for routing and guards)
│
├── lsmerge/                     LS-Merge, one file per stage
│   ├── chunking.py              to_chunks, from_chunks, chunk_mask, resize_matrix / dimensionality_match
│   ├── vae.py                   ChunkVAE, train_vae (AE → VAE curriculum), collect_training_chunks,
│   │                            input_activation_scales, freeze
│   ├── official_vae.py          OfficialVAECodec, load_official_vae, find_official_dir (uses ../external/ls-merge)
│   ├── codec.py                 vae_encode, encode_matrix, encode_model, decode_latents, write_latents,
│   │                            reconstruct_model, model_keys, role_ids
│   ├── alignment.py             gaussian_ot, gaussian_barycenter, barycenter_merge, depth_map
│   ├── operators.py             lerp, slerp, soup, task_arithmetic
│   └── merges.py                self_merge, homogeneous_merge, heterogeneous_merge,
│                                nmodel_heterogeneous_merge, role_set
│
├── cka_protected/               the method (Satyam Jha), one file per step
│   ├── routing.py               routing_check                       (transfer only if the source is better)
│   ├── cka.py                   layer_representations, linear_cka, cka_matrix, monotonic_match, match_layers
│   ├── task_vector.py           build_task_vectors                  (τ = z_S→T − z_T)
│   ├── fisher.py                layer_gradients, latent_gradients, latent_fisher
│   ├── delta_filters.py         trim_topk, fisher_damped (τ_FD), nullspace_projection (τ_old), random_control,
│   │                            filter_task_vectors
│   ├── guarded_merge.py         decoded_update, WeightPatcher, guarded_lambda_search
│   ├── pipeline.py              merge, prepare_vaes, save_run       (runs all steps in order)
│   └── demo.py                  build_demo_models, demo_config, demo
│
├── visualization/
│   ├── style.py                 palette, matplotlib defaults, save_fig, write_index (HTML gallery)
│   ├── report_plots.py          CKA heatmap, layer matching, task vectors, Fisher, latent alignment, λ search
│   ├── weight_plots.py          std / kurtosis per layer and role, heavy tails, k_proj PCA spectrum
│   ├── results_plots.py         benchmark bars and change vs target
│   └── recon_plots.py           VAE reconstruction fidelity
│
├── tests/test_smoke.py          13 tests covering every package (python -m pytest tests -q)
└── examples/                    run_pipeline.sh, transfer_math.jsonl, retain_general.jsonl, results_template.csv
```

Dependencies only point downwards: `common` ← `lsmerge` ← `cka_protected` ← CLIs, and
`visualization` uses `common` / `lsmerge`. LS-Merge can be used on its own without the method.
This folder is self-contained and does not modify anything in `src/` or `external/`.

## The method, step by step

| Step | What happens | Module · function |
|---|---|---|
| 0. Routing | Skip the merge if the source is not better than the target on the transfer fit split | `routing.routing_check` |
| 1. Layer matching | Linear CKA on mean-pooled activations; monotonic, one-to-one, partial matching | `cka.match_layers` |
| 2. Latent encoding | One frozen LS-Merge VAE per model; source resized to the target shape, encoded, Gaussian-OT aligned | `pipeline.prepare_vaes`, `task_vector.build_task_vectors` |
| 3. Task vector | τ = z<sub>S→T</sub> − z<sub>T</sub> | `task_vector.build_task_vectors` |
| 4a. New delta (default) | τ<sub>FD</sub> = (I + α F<sub>T</sub>)<sup>−1</sup> Trim<sub>k</sub>(τ) | `delta_filters.fisher_damped` |
| 4b. Old delta | τ<sub>old</sub> = (I − P<sub>U</sub>) τ, P<sub>U</sub> = UU<sup>⊤</sup> | `delta_filters.nullspace_projection` |
| 5. Guarded merge | W = W<sub>T</sub> + Dec<sub>T</sub>(z<sub>T</sub> + λτ′) − Dec<sub>T</sub>(z<sub>T</sub>); λ on the fit split, then a held-out guard | `guarded_merge.guarded_lambda_search` |

F<sub>T</sub> is the target's diagonal Fisher on the retain set, pulled back into latent space through
the decoder (`fisher.latent_gradients`). Residual decoding means λ = 0 returns the target exactly.

## Install and quick start

```bash
pip install -r requirements.txt
python -m pytest tests -q                    # 13 tests, under a minute on CPU
python run_merge.py --demo                   # tiny models, writes demo_out/
python visualize.py demo --out demo_figures  # every figure + demo_figures/index.html
```

The demo uses random tiny models, so its numbers are meaningless; it shows that every stage runs
(including the merge and fallback paths) and what each figure looks like.

## Real run

```bash
python run_merge.py \
  --source Qwen/Qwen2.5-7B --target google/gemma-3-1b-it \
  --transfer-data your_gsm8k.jsonl --retain-data your_general.jsonl \
  --delta fd --trim-k 0.2 --alpha 1.0 --lambdas 0.05 0.1 0.2 0.3 \
  --out runs/qwen_to_gemma_fd
python visualize.py report --run runs/qwen_to_gemma_fd
```

Data: JSONL with one `{"prompt": ..., "answer": ...}` per line. `--out` receives the merged model,
`merge_report.json` and `artifacts.npz`.

| `--delta` | What is merged | Use |
|---|---|---|
| `fd` (default) | τ<sub>FD</sub> = (I + αF<sub>T</sub>)<sup>−1</sup> Trim<sub>k</sub>(τ) | the method |
| `proj` | τ<sub>old</sub> = (I − P<sub>U</sub>)τ | previous version |
| `raw` | τ, unfiltered | ablation: does filtering help? |
| `random` | random direction with the same norm as τ<sub>FD</sub> | control: is the gain real transfer or just perturbation noise? |
 To guard on accuracy instead of NLL per character, replace `common/evaluation.py:nll_per_char`.

## Official LS-Merge VAE

The official code is not duplicated here; it is found automatically in the repo's `../external/ls-merge`
(override with the `LSMERGE_OFFICIAL_DIR` environment variable).

```bash
cd ../external/ls-merge
torchrun --standalone --nnodes=1 --nproc_per_node=4 train_tf_vae.py --dataset gemma-3-1b-it --save_path ../../cka_protected_merge/vae_gemma
cd ../../cka_protected_merge
python run_merge.py --vae-impl official --vae-source vae_qwen/<ckpt>.pt --vae-target vae_gemma/<ckpt>.pt ...
```

## Using LS-Merge on its own

```python
from common.config import Config
from lsmerge import (ChunkVAE, load_official_vae, reconstruct_model, self_merge,
                     homogeneous_merge, heterogeneous_merge, nmodel_heterogeneous_merge, role_set)

cfg = Config(device="cuda")
vae = ChunkVAE.load("vae_gemma.pt", cfg.device)
reconstruct_model(vae, gemma, cfg, write=True)                          # "+ VAE recon." baseline
self_merge(vae, gemma, cfg, n_samples=4, lam=0.5)                       # self-merging
homogeneous_merge(vae, [base, ft1, ft2], cfg, method="soup")            # lerp / slerp / task_arithmetic
heterogeneous_merge(vae_llama, vae, llama, gemma, cfg, lam=0.1, roles=role_set("both"))
nmodel_heterogeneous_merge([vae_a, vae_b, vae], [a, b, gemma], target_index=2, cfg=cfg)
```

## Credits

LS-Merge: Soro, Zhang, Andreis, Jo, Chong, Hwang. *LS-Merge: Merging Language Models in Latent
Space.* ICLR 2026 · https://ls-merge.github.io · https://github.com/sorobedio/ls-merge

```bibtex
@inproceedings{soro2026lsmerge,
  title     = {{LS}-Merge: Merging Language Models in Latent Space},
  author    = {Bedionita Soro and Aoxuan Silvia Zhang and Bruno Andreis and Jaehyeong Jo and Song Chong and Sung Ju Hwang},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=VSDV0SWwOC}
}
```

The merge operations in `lsmerge/` are re-implemented from the paper because the authors have not
released that part yet; the official VAE code lives in `../external/ls-merge`.
