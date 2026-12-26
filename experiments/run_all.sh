#!/usr/bin/env bash
# Slurm 网页选择此文件。默认按 config.yaml 顺序跑完所有实验。
set -euo pipefail

# Slurm may execute a spool copy with the original script directory as PWD.
for directory in "$(dirname -- "${BASH_SOURCE[0]}")" "$PWD" "$PWD/experiments"; do
    if [[ -f "$directory/config.yaml" && -f "$directory/run.py" ]]; then
        cd -- "$directory/.."
        # Slurm non-interactive shells may lack the conda shell function.
        if [[ ${CONDA_DEFAULT_ENV:-} != nano ]]; then
            if ! declare -F conda >/dev/null; then
                conda_bin="${CONDA_EXE:-$(type -P conda || true)}"
                for candidate in "$conda_bin" "$HOME"/{miniconda3,anaconda3,miniforge3,mambaforge}/bin/conda; do
                    if [[ -x "$candidate" ]]; then
                        hook="$("$candidate" shell.bash hook)"
                        eval "$hook"
                        break
                    fi
                done
            fi
            if ! declare -F conda >/dev/null; then
                echo "Conda unavailable. Set CONDA_EXE to the absolute path printed by 'conda info --base' followed by /bin/conda." >&2
                exit 1
            fi
            conda activate nano
        fi
        echo "Conda: $CONDA_DEFAULT_ENV | Python: $(command -v python)"
        export PYTHONUNBUFFERED=1
        exec python -m experiments.run "$@"
    fi
done

echo "Cannot locate experiments/config.yaml from $PWD" >&2
exit 1
