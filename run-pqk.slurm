#!/bin/bash
#SBATCH --job-name=pqkcapstone
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=dcs-2024
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# Submit with your site's authorized --partition and --account if required.
# Example: sbatch run-pqk.slurm depth-submit.py --qubits 10 20 --reps 1 4

# Select an existing Conda environment with PQK_CONDA_ENV (default: pqk).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Run this script using sbatch from the project directory}"
if [[ $# -lt 1 ]]; then echo 'Supply one of the four Python entry points.' >&2; exit 2; fi
case "$1" in
    tutorial-submit.py|tutorial-retrieve.py|depth-submit.py|depth-retrieve.py) ;;
    *) echo "Unknown entry point: $1" >&2; exit 2 ;;
esac

# If necessary, load your site's Conda module here before resolving the binary.
# Alternatively, set PQK_CONDA_EXE to the absolute path of your Conda executable.
CONDA_BIN="${PQK_CONDA_EXE:-${CONDA_EXE:-}}"
if [[ -z "$CONDA_BIN" ]]; then
    CONDA_BIN="$(type -P conda || true)"
fi
if [[ ! -x "$CONDA_BIN" ]]; then
    echo 'Conda unavailable. Load Conda or set PQK_CONDA_EXE to its executable path.' >&2
    exit 2
fi

ENV_NAME="csci4620capstone"
ENV_ARGS=(--name "$ENV_NAME")

export http_proxy=http://proxy:8888
export https_proxy="$http_proxy"
export PYTHONUNBUFFERED=1
srun --ntasks=1 "$CONDA_BIN" run --no-capture-output "${ENV_ARGS[@]}" python -u "$@"
