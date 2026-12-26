# Compatibility for the original SOAP, SPlus and one-GPU Slurm entry points.
experiment="$1"
profile="$2"
shift 2
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$profile" == smoke ]]; then
    exec bash experiments/run_all.sh "$experiment" --smoke "$@"
fi
exec bash experiments/run_all.sh "$experiment" "$@"
