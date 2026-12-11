#!/bin/bash
# Runs one Python script from src/ as a Ruche job (full-data config). Defaults: one A100, 8 CPUs, 64 GB, 24 h.
#   sbatch --job-name=NAME [--partition=... --time=... --mem=... --gres=...] slurm/job.sbatch SCRIPT.py [ARGS...]
#SBATCH --job-name=explore
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE

if [ -z "${SLURM_JOB_ID:-}" ] || [ "$#" -eq 0 ]; then echo "usage: sbatch [options] slurm/job.sbatch SCRIPT.py [ARGS...]" >&2; exit 2; fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
set -eo pipefail
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), partition $SLURM_JOB_PARTITION, started $(date)"
echo "commit $(git rev-parse --short HEAD 2>/dev/null || cat COMMIT 2>/dev/null), config $EXPLORE_CONFIG, command: $*"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
    # Fail fast and name the node if its GPU is unusable (lesson: "CUDA-capable device busy" nodes).
    if ! python -c "import torch; torch.zeros(1, device='cuda'); print('GPU ok:', torch.cuda.get_device_name(0))"; then
        echo "BAD GPU NODE: $(hostname)  -> resubmit with --exclude=$(hostname)" >&2; exit 3
    fi
fi
cd src
python -u "$@"
echo "finished $(date)"
