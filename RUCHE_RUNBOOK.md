# Ruche runbook: full-data runs, results and demo

This runbook replaces the unfinished Colab Part B. It runs our pipeline on the **full** Serendipity-2018 dataset (every user with ≥5 ratings) on the Ruche cluster (Paris-Saclay mesocentre). It then brings the weights and results back to the laptop for the report and the Streamlit demo.

It applies the lessons from our earlier Ruche projects (HMM / RUL-Fuse / OmniFuser runbooks):

| Lesson | Where it is applied |
|---|---|
| `conda init` / `conda activate` edit `~/.bashrc`, which Ruche forbids | `slurm/env.sh` uses `module load` + `source activate` |
| `--export=NONE` jobs start without the `module` command | `env.sh` sources `/etc/profile` |
| A conda env can fill the 50 GB home quota | Step 5: check `ruche-quota`, keep envs in `$WORKDIR` |
| pip's default torch lacks V100 kernels | Step 5: install torch from the `cu126` index |
| A job whose log folder is missing dies without a log | `run_all.sh` creates `logs/` |
| A GPU node can be broken ("CUDA-capable device busy") | Every GPU job checks CUDA first and exits with `BAD GPU NODE: <node>`; resubmit with `--exclude` |
| Compute nodes have no internet | All data is uploaded first; jobs read local files only |
| Interrupted work must resume, not restart | `run_full.py` skips models already finished; just resubmit |
| CRLF line endings break bash | `.gitattributes` forces LF for `*.sh` / `*.sbatch` |
| Thread pools larger than the granted cores slow everything down | `env.sh` sets the thread count to `SLURM_CPUS_PER_TASK` |
| Nothing on Ruche is backed up | Step 9: download the results as soon as they exist |

**What runs** (`bash slurm/run_all.sh`):

| Job | Partition | Does | Expected time |
|---|---|---|---|
| `ex-gpucheck` | gpu_test (V100) | CUDA works, GPU matches CPU, all unit tests pass | a few min |
| `ex-full` | gpua100 | Data prep (full config), POP, RecentPop, BPR, NeuMF, GMF, MLP, NeuMF-pre; picks the backbone on validation | a few hours (limit 24 h; resubmitting resumes) |
| `ex-final` | gpua100, 96 GB | `run_final.py`: transfer, popularity regression, shuffled controls, Explore sweep, λ/η selection, segments | 1–6 h |
| `ex-demo` | gpua100 | Builds the Streamlit cache for the full-data model | minutes |
| `ex-a2` (optional) | gpua100 | SerRec reproduction sensitivity check; only if the Colab repro checkpoints were uploaded | < 1 h |
| `ex-repro256` → `ex-repro256-eval` | gpua100 | SerRec reproduction pretrained with the **paper's batch size 256** (ours was 1024), then the same 20-split evaluation → `results/repro_serrec_b256.json`. Runs in parallel with `ex-full` (2 GPUs in total) | pretraining ≈ 2–6 h (see `est. epoch` in its log), evaluation < 1 h |

Times are estimates; the first epoch lines in the log tell you the real speed.

---

## 1. Laptop: get the code ready
From the repo root:
```bash
git status                     # must be clean
git push -u origin master
bash scripts/pack_for_ruche.sh # -> transfer/explore-data.tar.gz (73 MB) + explore-code.tar.gz + SHA256SUMS
```
If the GitHub repo is private and Ruche has no GitHub key or token, use `transfer/explore-code.tar.gz` instead of `git clone` in step 4.

## 2. Colab: save what is already done (Google Drive, no GPU needed)
Your Colab work is in Google Drive at `MyDrive/explore_mode/`. In drive.google.com, open that folder and download:

| Item | Needed? | Why |
|---|---|---|
| `results/repro_serrec.json`, `results/repro_pretrain.log`, `results/repro_eval.log` | **Yes** | The Part A paper-reproduction results; they exist nowhere else |
| `checkpoints/repro/gmf.pt`, `checkpoints/repro/mlp.pt` | **Yes** | The reproduction's pretrained models; needed for the sensitivity check (A2) |
| `results/full_relevance.json` + `checkpoints/{bpr,neumf,gmf,mlp,neumf_pre}.pt` (whichever exist) + `data/processed/` (except `repro_all.parquet`) | Optional | Lets Ruche **resume** the Part B models that Colab already finished. Use all three together or none of them: checkpoints only match the `data/processed` they were trained with |
| `results/full_run.log` | Optional | Shows which Part B models finished |

Drive downloads land flat in `Downloads`. The reproduction's `gmf.pt`/`mlp.pt` and Part B's `gmf.pt`/`mlp.pt` share names, and a duplicate becomes `gmf (1).pt`. Tell them apart by size: the reproduction files are about 24.6 MB each. Copy with **Git Bash** (in PowerShell, write paths without `<...>`):
```bash
cd "C:/Users/ali_a/OneDrive/Desktop/Deep Learning Project"; D=~/Downloads
cp $D/repro_serrec.json $D/repro_pretrain.log $D/repro_eval.log results/          # Part A results (committed)
mkdir -p checkpoints/repro && cp $D/gmf.pt $D/mlp.pt checkpoints/repro/          # the ~24.6 MB repro files (not in git)
# Part B resume pack for Ruche (never copy these into the local data/processed: that is the subsample)
S=transfer/colab_partB; mkdir -p $S/results $S/checkpoints $S/data/processed
cp $D/full_relevance.json $S/results/; cp $D/bpr.pt $D/neumf.pt $S/checkpoints/
cp $D/interactions.parquet $D/survey.parquet $D/movies.parquet $D/stats.json $S/data/processed/
tar -czf transfer/colab-partB.tar.gz -C $S results checkpoints data
```
The same in **PowerShell** (the commands above are Git Bash only):
```powershell
cd "C:\Users\ali_a\OneDrive\Desktop\Deep Learning Project"; $D = "$env:USERPROFILE\Downloads"
Copy-Item "$D\repro_serrec.json", "$D\repro_pretrain.log", "$D\repro_eval.log" results\
New-Item -ItemType Directory -Force checkpoints\repro | Out-Null; Copy-Item "$D\gmf.pt", "$D\mlp.pt" checkpoints\repro\
$S = "transfer\colab_partB"; "results", "checkpoints", "data\processed" | ForEach-Object { New-Item -ItemType Directory -Force "$S\$_" | Out-Null }
Copy-Item "$D\full_relevance.json" "$S\results\"; Copy-Item "$D\bpr.pt", "$D\neumf.pt" "$S\checkpoints\"
Copy-Item "$D\interactions.parquet", "$D\survey.parquet", "$D\movies.parquet", "$D\stats.json" "$S\data\processed\"
tar -czf transfer\colab-partB.tar.gz -C $S results checkpoints data
```
Only the checkpoints of models listed in `full_relevance.json` are useful; on Colab those were `bpr` and `neumf`. An unfinished model, such as Part B's `gmf (1).pt`, is retrained anyway.

**Optional: run the reproduction sensitivity check (A2) on the laptop instead of Ruche.** It uses the CPU and takes about 20–40 min:
```bash
cd src && python repro_serrec.py evaluate 20 unrated     # -> results/repro_serrec_unrated.json
```

## 3. Connect
PowerShell:
```powershell
$RucheLogin = "your-ruche-login"
$Ruche = "$RucheLogin@ruche.mesocentre.universite-paris-saclay.fr"
ssh $Ruche
```
- **Login node:** editing, git, submitting and reading logs only. Never compute there; every computation runs in a job.
- **`$WORKDIR` (`/workdir/<login>`, 500 GB):** put everything here.
- **`$HOME` (50 GB):** configuration only.

## 4. Code and data on Ruche
```bash
cd $WORKDIR
git clone https://github.com/taanakoum/Deep-Learning-Project.git explore   # or the tarball fallback below
cd explore && mkdir -p data/raw logs
```
Tarball fallback: from PowerShell on the laptop, `scp transfer\explore-code.tar.gz "${Ruche}:/workdir/$RucheLogin/"`. Then on Ruche:
```bash
mkdir -p $WORKDIR/explore && tar -xzf $WORKDIR/explore-code.tar.gz -C $WORKDIR/explore
```
Upload the data (PowerShell, laptop):
```powershell
scp transfer\explore-data.tar.gz transfer\SHA256SUMS "${Ruche}:/workdir/$RucheLogin/"
```
On Ruche:
```bash
cd $WORKDIR && sha256sum -c SHA256SUMS --ignore-missing       # must print: explore-data.tar.gz: OK
tar -xzf explore-data.tar.gz -C $WORKDIR/explore/data/raw
ls $WORKDIR/explore/data/raw/serendipity-sac2018               # training.csv answers.csv movies.csv README.txt
```
The dataset licence forbids redistribution: keep it in `$WORKDIR`, never in git.

**Resume from Colab** (BPR and NeuMF already trained). PowerShell:
```powershell
scp transfer\colab-partB.tar.gz "${Ruche}:/workdir/$RucheLogin/"
```
On Ruche:
```bash
tar -xzf $WORKDIR/colab-partB.tar.gz -C $WORKDIR/explore
```
This restores `results/full_relevance.json`, `checkpoints/{bpr,neumf}.pt` and `data/processed/`. `ex-full` then prints `bpr loaded from checkpoint (resume)` and trains only GMF, MLP and NeuMF-pre. A2 already ran on the laptop, so do not upload the repro checkpoints.

## 5. Environment (once)
```bash
module avail anaconda miniconda                 # note the exact module name
module load anaconda3/2023.09-0/none-none       # the module our earlier projects used
ls -ld ~/.conda; ruche-quota 2>/dev/null || quota -s   # if ~/.conda is a real folder and home is nearly full:
# mv ~/.conda $WORKDIR/.conda && ln -s $WORKDIR/.conda ~/.conda
conda create -n explore python=3.11 -y          # or: conda create -n explore --clone p14 -y   (reuse the HMM env)
source activate explore
python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
cd $WORKDIR/explore && python -m pip install --no-cache-dir -r requirements-ruche.txt
python -c "import torch, pandas, sklearn; print(torch.__version__, torch.version.cuda)"   # 2.14.1+cu126 12.6
```
- On the login node, `torch.cuda.is_available()` is `False`; that is normal.
- If the module or env name differs, edit `CONDA_MODULE` / `CONDA_ENV` at the top of `slurm/env.sh`.
- If `conda create` reports `PackagesNotFoundError`, add `-c conda-forge`.

## 6. Submit
```bash
cd $WORKDIR/explore
bash slurm/run_all.sh                 # prints the job IDs: gpucheck, full, final, demo (+ a2)
```
Each step starts only if the previous one succeeded. A failed step cancels the later ones automatically.

## 7. Monitor
You can log out; the jobs keep running.
```bash
bash slurm/status.sh                  # queue, today's jobs, key log lines, which results exist
squeue -u $USER                       # PD = waiting, R = running, (Dependency) = waits for the previous step
tail -f logs/ex-full-<jobid>.out      # one line per epoch: "bpr {'epoch': 3, 'loss': ..., 'val_ndcg': ...}"
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS,NodeList
scancel <jobid>                       # stop a job
```
**Healthy progress looks like this:**
- the gpucheck log ends with all `test_*.py OK`;
- the full log prints `device cuda`, then one line per epoch for each model (`bpr`, then `neumf`, `gmf`, `mlp`, `neumf_pre`) and a summary line after each model (`val … test … | sampled HR@10 …`), then `backbone: …`;
- the repro256 log prints `gmf 200 steps in …s -> est. epoch …s` (multiply by 20 epochs, twice: GMF then MLP), then one line per epoch;
- the final log prints `strict done`, `serrec done`, `transfer done`, `val cost done`, `test cost done`, `matched-accuracy: …`, `saved`.

## 8. Troubleshooting
| You see | Cause | Do |
|---|---|---|
| `BAD GPU NODE: ruche-gpuXX` | Broken GPU node | `bash slurm/run_all.sh --no-check --exclude=ruche-gpuXX` |
| `DUE TO TIME LIMIT` in ex-full | 24 h reached | `bash slurm/run_all.sh --no-check`. Finished models are reloaded (`loaded from checkpoint (resume)`), and only the interrupted one restarts |
| Later jobs vanished from `squeue` | An earlier step failed, so its dependants were cancelled | `tail -n 40 logs/<job>.out`, fix, resubmit (`scancel` anything stuck in `DependencyNeverSatisfied`) |
| `QOSMaxGRESPerUser` / long `PD` | Your GPU quota is in use, or the queue is busy | Wait (`squeue -u $USER`), or check `sinfo -s` for a freer partition (`--partition=gpu` = V100) |
| `CUDA out of memory` | Batch too large for the card | Lower `training.batch_size` in `config_full.yaml` (4096 → 2048), commit, `git pull` on Ruche, resubmit |
| `oom-kill` / `Killed` in ex-final | RAM | Raise `--mem` on the `ex-final` line of `slurm/run_all.sh` (96G → 160G) |
| `ModuleNotFoundError` | Env not activated in the job | Check `CONDA_ENV` in `slurm/env.sh`; run `source slurm/env.sh` on the login node to test |
| `$'\r': command not found` | CRLF line endings | `sed -i 's/\r$//' slurm/*.sh slurm/*.sbatch` (`.gitattributes` should prevent this) |
| `Disk quota exceeded` | Home is full | `ruche-quota`; move `~/.conda` to `$WORKDIR` (step 5); `rm -rf ~/.cache/pip` |
| `git pull` refuses: local changes to `results/final.json` | Ruche's run wrote the full-data `final.json` over the tracked local one | `bash slurm/collect.sh` first, then `git stash && git pull` |
| `no data: see RUCHE_RUNBOOK.md step 4` | Raw CSVs missing | Redo the data upload in step 4 |

## 9. Collect results and weights
When `status.sh` lists `results/final.json` and `checkpoints/demo_cache_config_full_40.pkl`:
```bash
cd $WORKDIR/explore && bash slurm/collect.sh       # -> $WORKDIR/explore_results.tar.gz + .sha256
```
The archive contains results JSONs, the backbone and baseline weights, the demo cache, logs and the commit hash, all under `results_full/`. Download it (PowerShell, laptop, repo root):
```powershell
scp "${Ruche}:/workdir/$RucheLogin/explore_results.tar.gz*" .
tar -xzf explore_results.tar.gz        # -> results_full/{results,checkpoints,logs}
```
Nothing on Ruche is backed up, so download as soon as the runs finish.

## 10. On the laptop: tables, figures, report
```bash
cd src
python make_figures.py ../results_full/results      # full-data tables.md + figures
python make_figures.py                              # local tables (now also picks up the reproduction JSONs)
```
Then:
- update the README results section with the full-data numbers;
- commit `results_full/results/` and `results/repro_*.json` (the checkpoints stay out of git);
- remember the commit rule: no Claude co-author line.

## 11. Streamlit demo
From the repo root (`pip install streamlit` once):
```bash
streamlit run app/streamlit_app.py                                         # local subsample model (ready now)
```
Full-data model: the cache from Ruche is self-contained, so no data or model is needed on the laptop.
```bash
cp results_full/checkpoints/demo_cache_config_full_40.pkl checkpoints/
EXPLORE_CONFIG=config_full.yaml streamlit run app/streamlit_app.py         # PowerShell: $env:EXPLORE_CONFIG="config_full.yaml"; streamlit run app/streamlit_app.py
```
The browser opens at http://localhost:8501. Moving the sliders only re-weights the cached scores.

## 12. Clean up
After the results are on the laptop and committed:
- `rm -rf $WORKDIR/explore/checkpoints $WORKDIR/*.tar.gz`;
- keep the conda env if you will run again.

To report GPU usage: `sacct -u $USER --starttime=<date> -X --format=JobID,JobName,Elapsed,AllocTRES%60,State`.
