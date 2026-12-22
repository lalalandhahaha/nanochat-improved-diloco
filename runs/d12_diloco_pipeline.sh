# Sourced by the Slurm entry points in this directory.
matrix_optimizer="$1"
profile="$2"
shift 2
if (( $# != 0 )); then
    echo "Unexpected arguments: $*" >&2
    exit 2
fi

case "$matrix_optimizer" in
    soap)  matrix_lr=0.003; precond_freq=10;  precond_solver=pogo ;;
    splus) matrix_lr=0.1;   precond_freq=100; precond_solver=eigh ;;
    *)
        echo "Choose soap or splus for the single-GPU check." >&2
        exit 2
        ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ! -f .venv/bin/activate ]]; then
    echo "Missing $PWD/.venv/bin/activate. Run uv sync --extra gpu once from this project on the Linux cluster." >&2
    exit 1
fi
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"

gpus=4
depth=12
device_batch_size=8
total_batch_size=524288
base_steps=21400
diloco_h=100
warmup_steps=40
base_eval_every=500
core_metric_every=500
sample_every=1000
sft_steps=-1
sft_eval_every=200
chatcore_every=200
base_eval_args=()
chat_eval_args=()
model_tag="d12-diloco-4gpu-$matrix_optimizer"

if [[ "$profile" == smoke ]]; then
    gpus=1
    depth=4
    device_batch_size=1
    total_batch_size=2048
    base_steps=4
    diloco_h=2
    precond_freq=2
    warmup_steps=1
    base_eval_every=-1
    core_metric_every=-1
    sample_every=-1
    sft_steps=2
    sft_eval_every=-1
    chatcore_every=-1
    base_eval_args=(--max-per-task=2 --split-tokens=4096)
    chat_eval_args=(--step="$sft_steps" --max-problems=2 --max-new-tokens=32)
    model_tag="smoke-1gpu-$matrix_optimizer"
fi

python - "$gpus" <<'PY'
import sys

import torch
import torch.distributed.run

requested = int(sys.argv[1])
visible = torch.cuda.device_count()
print(f"Python: {sys.executable} | PyTorch: {torch.__version__} | CUDA GPUs visible: {visible}")
if visible < requested:
    raise SystemExit(f"Need {requested} GPUs for this script. Check the Slurm GPU allocation.")
PY

results_root="$NANOCHAT_BASE_DIR/eval_results/$model_tag"
mkdir -p -- "$results_root"
results_dir="$(mktemp -d "$results_root/job-${SLURM_JOB_ID:-local}.XXXXXX")"
if [[ "$profile" == smoke ]]; then
    model_tag="$model_tag-${results_dir##*/}"
fi
if [[ -z "${WANDB_MODE:-}" ]]; then
    WANDB_MODE="$(python - <<'PY'
import netrc
import os
from urllib.parse import urlsplit

host = urlsplit(os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai")).hostname
try:
    credentials = netrc.netrc(os.environ.get("NETRC")).authenticators(host)
except (OSError, netrc.NetrcParseError):
    credentials = None
has_key = bool(os.environ.get("WANDB_API_KEY") or (credentials and credentials[2]))
print("online" if has_key else "offline")
PY
)"
fi
export WANDB_MODE
export WANDB_PROJECT="${WANDB_PROJECT:-nanochat-improved-diloco}"
export WANDB_RUN_GROUP="$model_tag/${results_dir##*/}"
export WANDB_DIR="${WANDB_DIR:-$results_dir}"
launcher=(python -m torch.distributed.run --standalone "--nproc_per_node=$gpus")
echo "Project: $PWD"
echo "Checkpoint tag: $model_tag"
echo "Results directory: $results_dir"
echo "W&B: $WANDB_MODE | project: $WANDB_PROJECT | group: $WANDB_RUN_GROUP"

"${launcher[@]}" -m scripts.base_train -- \
    --run="$model_tag-base-train" --model-tag="$model_tag" --device-type=cuda \
    --depth="$depth" --aspect-ratio=64 --head-dim=128 --window-pattern=SSSL \
    --max-seq-len=2048 --device-batch-size="$device_batch_size" --total-batch-size="$total_batch_size" \
    --num-iterations="$base_steps" --target-flops=-1 --target-param-data-ratio=-1 \
    --use-diloco=1 --diloco-H="$diloco_h" --diloco-outer-lr=0.75 --diloco-outer-momentum=0.9 \
    --matrix-optimizer="$matrix_optimizer" --matrix-lr="$matrix_lr" \
    --precond-freq="$precond_freq" --precond-solver="$precond_solver" --precond-max-dim=4096 \
    --embedding-lr=0.2 --unembedding-lr=0.004 --scalar-lr=0.5 \
    --weight-decay=0 --lambda-reg=0 \
    --warmup-steps="$warmup_steps" --warmdown-ratio=0.65 --final-lr-frac=0.05 \
    --eval-every="$base_eval_every" --eval-tokens=5242880 --eval-svd=-1 \
    --core-metric-every="$core_metric_every" --core-metric-max-per-task=500 \
    --sample-every="$sample_every" --save-every=-1 --resume-from-step=-1 \
    2>&1 | tee "$results_dir/base_train.log"

"${launcher[@]}" -m scripts.base_eval -- \
    --device-type=cuda --model-tag="$model_tag" --step="$base_steps" \
    --run="$model_tag-base-eval" \
    --eval=core,bpb,sample --device-batch-size="$device_batch_size" \
    --output-dir="$results_dir" "${base_eval_args[@]}" \
    2>&1 | tee "$results_dir/base_eval.log"

# Load weights only. SFT starts with fresh Muon + AdamW.
"${launcher[@]}" -m scripts.chat_sft -- \
    --run="$model_tag-sft" --model-tag="$model_tag" --model-step="$base_steps" --load-optimizer=0 \
    --num-iterations="$sft_steps" --device-batch-size="$device_batch_size" \
    --matrix-lr=0.02 --init-lr-frac=0.8 \
    --warmup-ratio=0.0 --warmdown-ratio=0.5 --final-lr-frac=0.0 \
    --eval-every="$sft_eval_every" --eval-tokens=20971520 \
    --chatcore-every="$chatcore_every" --chatcore-max-cat=-1 --chatcore-max-sample=24 \
    --mmlu-epochs=3 --gsm8k-epochs=4 \
    2>&1 | tee "$results_dir/chat_sft.log"

"${launcher[@]}" -m scripts.chat_eval -- \
    --source=sft --device-type=cuda --model-tag="$model_tag" \
    --run="$model_tag-chat-eval" \
    --batch-size="$device_batch_size" "${chat_eval_args[@]}" \
    2>&1 | tee "$results_dir/chat_eval.log"

echo "Completed all four stages. Results: $results_dir"
