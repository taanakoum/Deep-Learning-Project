#!/bin/bash
# Progress at a glance:  bash slurm/status.sh   (run from the repo root on the login node)
cd "$(dirname "$0")/.."
echo "== queue (PD pending, R running; (Dependency) waits for an earlier step)"
squeue -u "$USER" -o "%.10i %.14j %.9P %.2t %.10M %.10l %R"
echo; echo "== today's jobs"
sacct -u "$USER" --starttime=today -X --format=JobID,JobName%14,Partition,State%14,Elapsed,NodeList%16 2>/dev/null | grep -E "ex-|JobID"
echo; echo "== latest log lines"
for n in ex-gpucheck ex-full ex-final ex-demo ex-a2 ex-repro256 ex-repro256-eval; do
    f=$(ls -t logs/$n-*.out 2>/dev/null | head -1); [ -n "$f" ] || continue
    echo "-- $f"; grep -E "est. epoch|'epoch'|BAD GPU|Error|Traceback|Killed|CANCELLED|DUE TO TIME|finished|val .* test|resume|backbone|done|saved|matched|ours N@3" "$f" | tail -6
done
echo; echo "== results present"; ls -1 results/full_relevance.json results/final.json results/repro_serrec_unrated.json checkpoints/neumf_backbone.pt checkpoints/demo_cache_config_full_40.pkl results/repro_serrec_b256.json 2>/dev/null
