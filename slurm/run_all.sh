#!/bin/bash
# Submits the Ruche chain from the repo root:  bash slurm/run_all.sh [--no-check] [--exclude=ruche-gpuXX,...]
#   gpucheck (gpu_test, V100, <30 min)  ->  full (run_full.py: data prep + POP/RecentPop/BPR/NeuMF/GMF/MLP/NeuMF-pre, A100)
#   ->  final (run_final.py on the val-chosen backbone)  ->  demo (Streamlit cache for the full-data model)
#   plus, independent: a2 (SerRec reproduction sensitivity; only if checkpoints/repro/{gmf,mlp}.pt exist)
#   and repro256 -> repro256-eval (SerRec pretraining with the paper's batch 256, then evaluation)
# A failed step cancels its dependants (--kill-on-invalid-dep=yes). run_full resumes finished models, so after a
# timeout or a bad node just run this script again (use --no-check to skip the GPU check the second time).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results checkpoints data/processed    # a job whose log folder is missing dies without a log
CHECK=1; EXTRA=()
for a in "$@"; do
    case "$a" in --no-check) CHECK=0 ;; --exclude=*) EXTRA+=("$a") ;; *) echo "unknown option $a" >&2; exit 2 ;; esac
done
[ -f data/raw/serendipity-sac2018/training.csv ] || [ -f data/processed/interactions.parquet ] || { echo "no data: see RUCHE_RUNBOOK.md step 4" >&2; exit 2; }
sub() { sbatch --parsable --kill-on-invalid-dep=yes ${EXTRA[@]+"${EXTRA[@]}"} "$@"; }   # bash 4.2-safe empty arrays
DEP=()
if [ "$CHECK" = 1 ]; then
    C=$(sub --job-name=ex-gpucheck --partition=gpu_test --time=00:30:00 --mem=16G --cpus-per-task=4 slurm/job.sbatch gpu_check.py)
    echo "gpucheck $C"; DEP=(--dependency=afterok:$C)
fi
F=$(sub ${DEP[@]+"${DEP[@]}"} --job-name=ex-full --time=24:00:00 --mem=64G slurm/job.sbatch run_full.py);                       echo "full     $F"
R=$(sub --dependency=afterok:$F --job-name=ex-final --time=16:00:00 --mem=96G slurm/job.sbatch run_final.py ../checkpoints/neumf_backbone.pt); echo "final    $R"
D=$(sub --dependency=afterok:$R --job-name=ex-demo --time=01:00:00 --mem=32G slurm/job.sbatch -c "import demo; demo.build('../checkpoints/neumf_backbone.pt'); print('demo cache written')"); echo "demo     $D"
if [ -f checkpoints/repro/gmf.pt ] && [ -f checkpoints/repro/mlp.pt ] && [ ! -f results/repro_serrec_unrated.json ]; then
    A=$(sub --job-name=ex-a2 --time=04:00:00 --mem=48G slurm/job.sbatch repro_serrec.py evaluate 20 unrated);        echo "a2       $A"
fi
# Paper-fidelity check: SerRec pretraining with the paper's batch size 256 (ours used 1024 on Colab), then the same evaluation.
# Independent of the chain above; skipped once results/repro_serrec_b256.json exists.
if [ ! -f results/repro_serrec_b256.json ]; then
    B=$(sub ${DEP[@]+"${DEP[@]}"} --job-name=ex-repro256 --time=16:00:00 --mem=48G slurm/job.sbatch repro_serrec.py pretrain 20 256 b256); echo "repro256 $B"
    E=$(sub --dependency=afterok:$B --job-name=ex-repro256-eval --time=04:00:00 --mem=48G slurm/job.sbatch repro_serrec.py evaluate 20 rated b256); echo "r256eval $E"
fi
echo "monitor: bash slurm/status.sh"
