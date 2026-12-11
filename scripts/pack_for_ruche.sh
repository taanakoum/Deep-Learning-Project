#!/bin/bash
# Laptop (Git Bash), from the repo root:  bash scripts/pack_for_ruche.sh
# -> transfer/explore-data.tar.gz   : the 4 dataset files the code reads (not the 3 others), never into git
# -> transfer/explore-code.tar.gz   : fallback if you do not clone from GitHub (git archive of HEAD)
# -> transfer/colab-artifacts.zip   : only repacked if you put the Colab download in transfer/colab/ (see runbook step 2)
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p transfer
tar -czf transfer/explore-data.tar.gz -C data/raw serendipity-sac2018/training.csv serendipity-sac2018/answers.csv serendipity-sac2018/movies.csv serendipity-sac2018/README.txt
git archive --format=tar.gz -o transfer/explore-code.tar.gz HEAD
git rev-parse HEAD > transfer/COMMIT
(cd transfer && sha256sum explore-data.tar.gz explore-code.tar.gz > SHA256SUMS && cat SHA256SUMS); ls -lh transfer
