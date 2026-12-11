# Loads the Explore Mode environment on Ruche, in a job or a login shell:   source slurm/env.sh
# Lessons from the HMM/RUL-Fuse/OmniFuser Ruche work:
#  - never `conda init` / `conda activate` (they edit ~/.bashrc): module load + source activate;
#  - --export=NONE jobs start without the `module` command: load /etc/profile first;
#  - every Ruche job of this project uses the FULL-data config.
CONDA_MODULE="${CONDA_MODULE:-anaconda3/2023.09-0/none-none}"   # check: module avail anaconda miniconda
CONDA_ENV="${CONDA_ENV:-explore}"

if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module purge
module load "$CONDA_MODULE"
source activate "$CONDA_ENV"

if [ -z "${WORKDIR:-}" ]; then echo "WORKDIR is not set (Ruche defines it at login)." >&2; return 1 2>/dev/null || exit 1; fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export EXPLORE_CONFIG="$REPO/config_full.yaml"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
# thread pools larger than the granted cores slow everything down
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
