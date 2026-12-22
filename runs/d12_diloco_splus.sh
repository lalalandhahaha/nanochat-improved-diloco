#!/usr/bin/env bash
# Submit with four GPUs.
set -euo pipefail

# Slurm may run a copied script while keeping the submitted working directory.
for runs_dir in "$(dirname -- "${BASH_SOURCE[0]}")" "$PWD" "$PWD/runs"; do
    if [[ -f "$runs_dir/d12_diloco_pipeline.sh" ]]; then
        source "$runs_dir/d12_diloco_pipeline.sh" splus full "$@"
        exit
    fi
done

echo "Cannot find the project runs directory. Submit this script from the project root or its runs directory." >&2
exit 1
