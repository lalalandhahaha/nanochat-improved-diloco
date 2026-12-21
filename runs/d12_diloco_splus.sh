#!/usr/bin/env bash
# Run from the project with: bash runs/d12_diloco_splus.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Use the first four visible GPUs. Override CUDA_VISIBLE_DEVICES before launch.
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi
export WANDB_MODE="${WANDB_MODE:-offline}"
model_tag="d12-diloco-4gpu-splus"
base_steps=21400

# 8 sequences per GPU x 2048 tokens x 4 GPUs x 8 accumulation steps = 524288 tokens.
torchrun --standalone --nproc_per_node=4 -m scripts.base_train -- \
    --run=dummy \
    --model-tag="$model_tag" \
    --device-type=cuda \
    --depth=12 --aspect-ratio=64 --head-dim=128 --window-pattern=SSSL \
    --max-seq-len=2048 --device-batch-size=8 --total-batch-size=524288 \
    --num-iterations="$base_steps" --target-flops=-1 --target-param-data-ratio=-1 \
    --use-diloco=1 --diloco-H=100 --diloco-outer-lr=0.75 --diloco-outer-momentum=0.9 \
    --matrix-optimizer=splus --matrix-lr=0.1 \
    --precond-freq=100 --precond-solver=eigh --precond-max-dim=4096 \
    --embedding-lr=0.2 --unembedding-lr=0.004 --scalar-lr=0.5 \
    --weight-decay=0 --lambda-reg=0 \
    --warmup-steps=40 --warmdown-ratio=0.65 --final-lr-frac=0.05 \
    --eval-every=500 --eval-tokens=5242880 --eval-svd=-1 \
    --core-metric-every=500 --core-metric-max-per-task=500 \
    --sample-every=1000 --save-every=-1 --resume-from-step=-1

# The reference SFT completed one epoch at step 933. Keep dataset-driven stopping.
# Load weights only. SFT uses fresh Muon + AdamW and the original Muon base LR.
torchrun --standalone --nproc_per_node=4 -m scripts.chat_sft -- \
    --run=d12_diloco_4gpu_splus_sft \
    --model-tag="$model_tag" --model-step="$base_steps" --load-optimizer=0 \
    --num-iterations=-1 --device-batch-size=8 \
    --matrix-lr=0.02 --init-lr-frac=0.8 \
    --warmup-ratio=0.0 --warmdown-ratio=0.5 --final-lr-frac=0.0 \
    --eval-every=200 --eval-tokens=20971520 \
    --chatcore-every=200 --chatcore-max-cat=-1 --chatcore-max-sample=24 \
    --mmlu-epochs=3 --gsm8k-epochs=4
