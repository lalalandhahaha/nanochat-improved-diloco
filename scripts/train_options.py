"""Command-line options shared by training scripts and the experiment launcher."""
import argparse

from nanochat.matrix_options import MATRIX_OPTIMIZER_DEFAULTS


def validate_diloco_intervals(args, H, num_iterations):
    """Final evaluation follows the forced sync, even for a partial round."""
    if not args.use_diloco:
        return
    if H <= 0:
        raise ValueError("DiLoCo H must be positive")
    for name in ("eval_every", "core_metric_every"):
        interval = getattr(args, name)
        if 0 < interval < num_iterations and interval % H:
            raise ValueError(
                f"--{name.replace('_', '-')}={interval} must be a multiple of "
                f"the active DiLoCo H={H} for intermediate evaluation"
            )


def validate_sft_intervals(args):
    """Only evaluate shared weights between DiLoCo rounds or after the final sync."""
    if args.diloco_H < 1:
        raise ValueError("SFT diloco-H must be positive")
    for interval in (args.eval_every, args.chatcore_every):
        intermediate = args.num_iterations <= 0 or interval < args.num_iterations
        if intermediate and interval > 0 and interval % args.diloco_H:
            raise ValueError("Intermediate SFT evaluation intervals must be multiples of --diloco-H")


def add_recovery_options(parser):
    parser.add_argument("--recovery-dir", help="Directory for rolling per-rank training snapshots")
    parser.add_argument("--recovery-step", type=int, default=0, help="Restore this rolling snapshot")


def base_parser():
    parser = argparse.ArgumentParser(description="Pretrain base model")
    add_recovery_options(parser)
    # Logging
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    # Runtime
    parser.add_argument("--device-type", type=str, default="cuda", help="cuda|cpu|mps (empty = autodetect)")
    # FP8 training
    parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
    parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
    # Model architecture
    parser.add_argument("--architecture", choices=("gpt", "llama"), default="gpt")
    parser.add_argument("--hidden-size", type=int, help="override depth-based width, divisible by head-dim")
    parser.add_argument("--intermediate-size", type=int, help="LLaMA SwiGLU inner width")
    parser.add_argument("--kv-heads", type=int, help="number of KV heads (default: all query heads)")
    parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
    parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
    parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
    parser.add_argument("--window-pattern", help="attention pattern (default: GPT SSSL, LLaMA L)")
    # Training horizon (only one used, in order of precedence)
    parser.add_argument("--num-iterations", type=int, default=214000, help="explicit number of optimization steps (-1 = disable)")
    parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
    parser.add_argument("--target-param-data-ratio", type=float, default=20, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
    # Optimization
    parser.add_argument("--device-batch-size", type=int, default=16, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
    parser.add_argument("--total-batch-size", type=int, default=524288, help="total batch size in tokens. decent numbers are e.g. 524288. (-1 = auto-compute optimal)")
    parser.add_argument("--embedding-lr", type=float, default=0.2, help="learning rate for embedding parameters (Adam)")
    parser.add_argument("--unembedding-lr", type=float, default=0.004, help="learning rate for unembedding parameters (Adam)")
    parser.add_argument("--weight-decay", type=float, default=0.00, help="weight decay for Transformer matrices")
    parser.add_argument("--matrix-optimizer", choices=tuple(MATRIX_OPTIMIZER_DEFAULTS), default="muon", help="SOAP and SPlus require --use-diloco=1")
    parser.add_argument("--matrix-lr", type=float, default=None, help="base matrix LR before batch scaling (Muon 0.02, SOAP 0.003, SPlus 0.1)")
    parser.add_argument("--precond-freq", type=int, default=None, help="local steps between basis updates (SOAP 10, SPlus 100)")
    parser.add_argument("--precond-max-dim", type=int, default=4096, help="skip preconditioning dimensions larger than this size")
    parser.add_argument("--precond-solver", choices=["pogo", "eigh", "subspace"], default=None, help="basis update solver (SOAP pogo, SPlus eigh)")
    parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
    parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
    parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
    parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
    # Evaluation
    parser.add_argument("--eval-every", type=int, default=500, help="evaluate val bpb every N steps (must be a multiple of H with DiLoCo; -1 = disable)")
    parser.add_argument("--eval-svd", type=int, default=-1, help="analyze weight spectra every N steps (-1 = disable)")
    parser.add_argument("--eval-tokens", type=int, default=10*524288, help="number of tokens to evaluate val loss on")
    parser.add_argument("--core-metric-every", type=int, default=500, help="evaluate CORE metric every N steps (must be a multiple of H with DiLoCo; -1 = disable)")
    parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
    parser.add_argument("--sample-every", type=int, default=1000, help="sample from model every N steps (-1 = disable)")
    parser.add_argument("--save-every", type=int, default=5000, help="save checkpoints every N steps (-1 = only at end)")
    # Output
    parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
    # DiLoCo distributed training
    parser.add_argument("--use-diloco", type=int, choices=[0, 1], default=1, help="0 no use DiLoCo, 1 use DiLoCo")
    parser.add_argument("--diloco-H", type=int, default=100, help="number of inner optimization steps before outer synchronization")
    parser.add_argument("--diloco-aggregation", choices=("mean", "isoloco"), default="mean", help="outer aggregation for local training")
    parser.add_argument("--isoloco-orthogonalize-object", choices=("gradient", "update"), default="gradient",
                        help="apply ISO-C to averaged pseudo-gradients or to the momentum-adjusted update")
    parser.add_argument("--diloco-outer-lr", type=float, default=0.75, help="outer optimizer learning rate (SGD with momentum)")
    parser.add_argument("--diloco-outer-momentum", type=float, default=0.9, help="outer optimizer momentum coefficient")

    # lambda_reg setting
    parser.add_argument("--lambda-reg", type=float, default=0.0, help="regularization coefficient for lm_head spectral concentration regularization")
    return parser


def sft_parser():
    parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
    add_recovery_options(parser)
    parser.add_argument("--save-every", type=int, default=-1, help="Steps between rolling SFT snapshots")
    parser.add_argument("--mode", choices=("ddp", "diloco"), default="ddp", help="SFT synchronization mode")
    parser.add_argument("--diloco-H", type=int, default=100)
    parser.add_argument("--diloco-outer-lr", type=float, default=0.75)
    parser.add_argument("--diloco-outer-momentum", type=float, default=0.9)
    # Logging
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    # Runtime
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    # Model loading
    parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
    parser.add_argument("--output-tag", default=None, help="SFT checkpoint directory name (default: same as input model tag)")
    parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
    parser.add_argument("--load-optimizer", type=int, default=0, help="warm-start optimizer from pretrained checkpoint (0=no, 1=yes)")
    # Training horizon
    parser.add_argument("--num-iterations", type=int, default=-1, help="number of optimization steps (-1 = full epoch)")
    # Batch sizes (default: inherit from pretrained checkpoint)
    parser.add_argument("--max-seq-len", type=int, default=None, help="max context length (default: inherit from pretrain)")
    parser.add_argument("--device-batch-size", type=int, default=4, help="per-device batch size (default: inherit from pretrain)")
    parser.add_argument("--total-batch-size", type=int, default=None, help="total batch size in tokens (default: inherit from pretrain)")
    # Optimization (default: inherit from pretrained checkpoint)
    parser.add_argument("--embedding-lr", type=float, default=None, help="learning rate for embedding parameters (Adam) (default: inherit from pretrain)")
    parser.add_argument("--unembedding-lr", type=float, default=None, help="learning rate for unembedding parameters (Adam) (default: inherit from pretrain)")
    parser.add_argument("--matrix-lr", type=float, default=None, help="learning rate for matrix parameters (Muon) (default: inherit from pretrain)")
    parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
    parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
    parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
    parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
    # Evaluation
    parser.add_argument("--eval-every", type=int, default=200, help="evaluate val bpb every N steps (-1 = disable)")
    parser.add_argument("--eval-tokens", type=int, default=40*524288, help="number of tokens to evaluate val loss on")
    parser.add_argument("--chatcore-every", type=int, default=200, help="evaluate ChatCORE metric every N steps (-1 = disable)")
    parser.add_argument("--chatcore-max-cat", type=int, default=-1, help="max problems per categorical task for ChatCORE")
    parser.add_argument("--chatcore-max-sample", type=int, default=24, help="max problems per generative task for ChatCORE")
    # Data mixture
    parser.add_argument("--mmlu-epochs", type=int, default=3, help="number of epochs of MMLU in training mixture (teaches Multiple Choice)")
    parser.add_argument("--gsm8k-epochs", type=int, default=4, help="number of epochs of GSM8K in training mixture (teaches Math and Tool Use)")
    return parser
