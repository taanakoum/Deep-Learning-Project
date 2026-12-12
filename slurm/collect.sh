#!/bin/bash
# Packs the Ruche results for the laptop:  bash slurm/collect.sh   ->  $WORKDIR/explore_results.tar.gz (+ .sha256)
# Contents unpack as results_full/{results,checkpoints,logs}/ so they never overwrite the local subsample results.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$WORKDIR/explore_results.tar.gz"; S=$(mktemp -d); mkdir -p "$S/results_full/results" "$S/results_full/checkpoints"
for f in full_relevance.json final.json repro_serrec.json repro_serrec_unrated.json repro_serrec_b256.json; do [ -f results/$f ] && cp results/$f "$S/results_full/results/"; done
for f in neumf_backbone.pt bpr.pt neumf.pt neumf_pre.pt gmf.pt mlp.pt demo_cache_config_full_40.pkl; do [ -f checkpoints/$f ] && cp checkpoints/$f "$S/results_full/checkpoints/"; done
[ -d checkpoints/repro_b256 ] && cp -r checkpoints/repro_b256 "$S/results_full/checkpoints/"
cp -r logs "$S/results_full/logs"; [ -f data/processed/stats.json ] && cp data/processed/stats.json "$S/results_full/results/data_stats.json"
git rev-parse HEAD > "$S/results_full/COMMIT" 2>/dev/null || true
tar -czf "$OUT" -C "$S" results_full && (cd "$WORKDIR" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256")
rm -rf "$S"; ls -lh "$OUT"; cat "$OUT.sha256"
