#!/usr/bin/env bash
# End-to-end example: Qwen2.5-7B (math) -> Gemma-3-1B-it with CKA + Protected Latent Interpolation.
# Replace the example JSONL files with your real GSM8K / general-knowledge splits.
set -euo pipefail
cd "$(dirname "$0")/.."

# (optional) 1. train the official LS-Merge VAEs, one per model (multi-GPU, from the official repo)
#   cd ../external/ls-merge
#   torchrun --standalone --nnodes=1 --nproc_per_node=4 train_tf_vae.py --dataset gemma-3-1b-it --save_path ../../cka_protected_merge/vae_gemma
#   (add a Qwen2.5-7B entry to modelzoos/zoo_config.yaml and train a second VAE the same way)
#   cd ../../cka_protected_merge

# 2. run the method (built-in role-conditioned ChunkVAE is trained on the fly if no checkpoints are given)
python run_merge.py \
  --source Qwen/Qwen2.5-7B --target google/gemma-3-1b-it \
  --transfer-data examples/transfer_math.jsonl --retain-data examples/retain_general.jsonl \
  --delta fd --trim-k 0.2 --alpha 1.0 --lambdas 0.05 0.1 0.2 0.3 \
  --out runs/qwen_to_gemma_fd

#    same run with the official VAE checkpoints instead:
# python run_merge.py --vae-impl official \
#   --vae-source vae_qwen/best.pt --vae-target vae_gemma/best.pt ... --out runs/qwen_to_gemma_official

#    baselines for the comparison table:
# python run_merge.py ... --delta proj   --out runs/qwen_to_gemma_proj     # old delta
# python run_merge.py ... --delta raw    --out runs/qwen_to_gemma_raw      # no filtering
# python run_merge.py ... --delta random --out runs/qwen_to_gemma_random   # control

# 3. figures
python visualize.py report  --run runs/qwen_to_gemma_fd
python visualize.py weights --model google/gemma-3-1b-it --model Qwen/Qwen2.5-7B --label Gemma --label Qwen --out runs/weights_figs
python visualize.py results --csv examples/results_template.csv --out runs/results_figs
