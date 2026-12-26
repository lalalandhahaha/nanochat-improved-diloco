#!/usr/bin/env bash
# Slurm 网页选择此文件。默认按 config.yaml 顺序跑完所有实验。
set -euo pipefail

# Slurm may execute a spool copy with the original script directory as PWD.
for directory in "$(dirname -- "${BASH_SOURCE[0]}")" "$PWD" "$PWD/experiments"; do
    if [[ -f "$directory/config.yaml" && -f "$directory/run.py" ]]; then
        cd -- "$directory/.."
        if [[ ! -f .venv/bin/activate ]]; then
            echo "Missing $PWD/.venv/bin/activate" >&2
            exit 1
        fi
        source .venv/bin/activate
        export PYTHONUNBUFFERED=1
        exec python -m experiments.run "$@"
    fi
done

echo "Cannot locate experiments/config.yaml from $PWD" >&2
exit 1
