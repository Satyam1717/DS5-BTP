# DS5-BTP · Model Merging Across Architectures

B.Tech Project on transferring a specialist skill (e.g. maths) from a **source** LLM into a
**target** LLM of a different architecture, while keeping the target's architecture and tokenizer
and limiting regressions: **T + S → M**. All methods build on
[LS-Merge](https://ls-merge.github.io) (ICLR 2026), which merges models in a learned latent space.

## Team and methods

| Member | Roll no. | Method |
|---|---|---|
| Satyam Jha | B23CS1066 | CKA + Protected Latent Interpolation → [`cka_protected_merge/`](cka_protected_merge/) |
| Yateen | B23CS1082 | FPM & BDM (functional projection merge, behaviour distillation merge) |
| Pawar Yuvraj Pramod | B23CS1051 | FSALM (measured routing, structured VAE, layer OT, guarded latent edits) |

## Repository layout

```
DS5-BTP/
├── src/                    shared LS-Merge implementation
│   ├── merge/              VAE bridge, latent merge operators, weight-space baselines
│   ├── align/              Gaussian OT and mean/std alignment, shape mapping
│   ├── pipeline/           merge pipeline
│   └── visualization/      latent PCA visualisation
├── scripts/                run_latent_merge.py, visualize_latent_pca.py, tests
├── configs/                merge_default.yaml
├── external/ls-merge/      official LS-Merge code (VAE training)
└── cka_protected_merge/    CKA + Protected Latent Interpolation (self-contained, own README)
```

## Quick start

```bash
pip install -r requirements.txt

# shared LS-Merge pipeline
python scripts/run_latent_merge.py --dry-run --align --strategy lerp --lam 0.1

# CKA + Protected Latent Interpolation
cd cka_protected_merge
pip install -r requirements.txt
python -m pytest tests -q                    # smoke tests
python visualize.py demo --out demo_figures  # tiny CPU demo + all figures
```

See [`cka_protected_merge/README.md`](cka_protected_merge/README.md) for the full method, real-run
commands and the `--delta fd | proj | raw | random` options.

## Working on the repo

Each method is developed on its own branch and merged into `master` through a pull request:

```bash
git fetch origin
git checkout -b feature/<method-name> origin/master
# work, then:
git push -u origin feature/<method-name>
```

Please don't commit `__pycache__/`, model checkpoints (`*.pt`, `*.safetensors`) or run outputs.

## Reference

Soro, Zhang, Andreis, Jo, Chong, Hwang. *LS-Merge: Merging Language Models in Latent Space.*
ICLR 2026. [Project page](https://ls-merge.github.io) · [Code](https://github.com/sorobedio/ls-merge)
