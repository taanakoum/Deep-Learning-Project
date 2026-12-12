# Explore Mode: controllable serendipitous recommendation on Serendipity-2018

Deep Learning course project. We build a recommender with an **Explore Mode** slider that trades relevance for serendipity, and test it on the MovieLens **Serendipity-2018** dataset. That dataset contains real user judgements of which recommended movies were serendipitous.

```
F(u, i) = λ · R(u, i)  +  (1 − λ) · [ η · S(u, i) + (1 − η) · D(u, i) ]
          relevance          serendipity head    unexpectedness
          (NeuMF)            (SerRec, frozen)    (distance from the user's history)
```

All three scores are min-max normalised per user. λ = 1 gives conventional recommendations; lower λ explores more.

## Research questions
| | Question | Where it is answered |
|---|---|---|
| RQ1 | Does NeuMF beat simpler baselines (BPR-MF, popularity, recency) on a leakage-free split? | `run_relevance_final.py`, `run_full.py` |
| RQ2 | Do NeuMF representations transfer to serendipity prediction (the SerRec idea)? | `run_final.py` (transfer section), `repro_serrec.py` |
| RQ3 | Does Explore re-ranking raise serendipity at an acceptable accuracy cost? | `run_final.py` (sweep, matched-accuracy selection) |

## Repository layout
```
config.yaml            local subsample config (all survey users + 7,000 users; CPU)
config_full.yaml       full-data config for Colab (all users; select with EXPLORE_CONFIG=config_full.yaml)
src/
  data.py              load raw CSVs, global-timeline split, labels, survey pairs → data/processed/*.parquet
  models.py            BPR-MF, NeuMF (GMF/MLP/both), neumf_from_pretrained (NeuMF-pre)
  train.py             training loop: negative sampling, AdamW or Adam+L2, early stopping on val NDCG@10, train+val refit
  evaluation.py        full-catalog Recall/NDCG/HR@10, NCF sampled protocol (1 held-out vs 100 negatives)
  metrics.py           NDCG, ILD, novelty
  baselines.py         popularity, recent popularity, ItemKNN, NCF protocol
  serrec.py            frozen-backbone serendipity head (linear, LBFGS to convergence)
  exploration.py       unexpectedness: embedding centroid, genre, co-occurrence surprisal; normalisation
  analysis.py          popularity-confound regression, shuffled-history control, KNN distance, Pareto front
  survey_eval.py       survey lists (strict / SerRec-style) and NDCG relative to random with bootstrap CIs
  run_tuning.py        validation-only grid for BPR and NeuMF (negatives K, dim, L2)
  run_pretrain.py      GMF + MLP pretraining → NeuMF-pre (seed as argument)
  run_relevance_final.py  RQ1, local: tuned models × 3 seeds, refit, baselines, paired bootstrap
  run_full.py          RQ1, full dataset (Colab GPU); picks the backbone on validation
  run_final.py         RQ2 + RQ3: transfer, unexpectedness, controls, Explore sweep, λ/η selection, segments
  repro_serrec.py      faithful reproduction of the SerRec paper (Pandey et al., CIKM 2018)
  make_figures.py      results/tables.md + results/figures/*.png, generated only from the JSONs
  demo.py              cached scores for the interactive demo
notebooks/
  01_data_preparation.ipynb
  02_relevance_models.ipynb
  03_serendipity_explore_demo.ipynb   (includes the interactive λ slider demo)
  colab_full_run.ipynb                (full-data run + paper reproduction on a Colab GPU)
app/streamlit_app.py   interactive Explore Mode demo (sliders for λ, η, unexpectedness measure, unpopularity)
tests/                 unit tests (run each with python tests/<file>.py)
results/               result JSONs, logs, tables.md, figures/
slurm/                 Ruche cluster jobs: env.sh, job.sbatch, run_all.sh (chain), status.sh, collect.sh
scripts/pack_for_ruche.sh   laptop: pack data + code for upload to Ruche
RUCHE_RUNBOOK.md       step-by-step full-data runs on Ruche → results → demo
make_notebooks.py, make_colab.py   build the notebooks and the Colab bundle (colab/*.zip, not in git)
PROGRESS.md            chronological development log and task tracker
```

## Setup
```bash
pip install -r requirements.txt
```
**Data (not in the repo; the licence forbids redistribution).** Download `serendipity-sac2018.zip` from https://grouplens.org/datasets/serendipity-2018/. Unzip it so that the CSVs sit in `data/raw/serendipity-sac2018/` (`training.csv`, `answers.csv`, `movies.csv`, ...). Checkpoints go to `checkpoints/`, which is also git-ignored.

## How to run
**Local (CPU, subsample):**
```bash
cd src
python -c "from data import *; save(*prepare())"     # or notebook 01
python run_tuning.py                                  # several hours on CPU
for s in 42 123 2026; do python run_pretrain.py $s; python run_relevance_final.py $s; done
cp ../checkpoints/neumf_pre_adamw_s42.pt ../checkpoints/neumf_backbone.pt   # backbone chosen on validation
python run_final.py ../checkpoints/neumf_backbone.pt # RQ2 + RQ3, about 30 min
python make_figures.py                                # → results/tables.md, results/figures/
```
**Ruche cluster (GPU, full dataset): see [RUCHE_RUNBOOK.md](RUCHE_RUNBOOK.md).** One command submits the whole chain (`bash slurm/run_all.sh`), and the results come back as `results_full/`.

**Colab (used for the paper reproduction, Part A):** run `python make_colab.py` and upload `colab/explore_mode_bundle.zip` to `MyDrive/explore_mode/`. Then open `notebooks/colab_full_run.ipynb` in Colab and run the cells top to bottom:
- Part A: SerRec reproduction;
- Part B: our pipeline on all users.

Results persist on Drive, and `run_full.py` resumes after a disconnect. Part B moved to Ruche after the free Colab GPU quota ran out.

**Demo (after the backbone exists in `checkpoints/neumf_backbone.pt`):**
```bash
streamlit run app/streamlit_app.py
```
The first start scores the catalogue once (a few seconds) and caches the result in `checkpoints/demo_cache_40.pkl`. After that, every slider move only re-weights cached scores; no model is called. For each movie the app shows its relevance, serendipity and unexpectedness scores and a plain-language reason (familiar or new genres, how well known it is). It also compares the Explore list with the conventional list: overlap, popularity, genre diversity.

**Tests:**
```bash
for t in tests/*.py; do python $t; done
```
They cover the metrics, models, NeuMF-pre blending, frozen-backbone invariance (backbone and relevance scores unchanged), leakage invariants and the analysis helpers.

## Evaluation design (why it looks the way it does)
- **Leakage-free split (Ji et al. 2023).** The split uses global time cutoffs: train < 2016-12-30 ≤ val < 2017-03-31 ≤ test. Popularity and all statistics use training data only. The survey pairs are removed from the interactions.
- **Relevance.** Full-catalog Recall/NDCG/HR@10 on fixed user samples. We also report the NCF sampled protocol (1 held-out item vs 100 negatives) as the "laxer" view.
- **Survey (serendipity) evaluation, two protocols.**
  - **Strict:** rank only the movies each user judged.
  - **SerRec-style (the paper's):** the same lists plus 5 assumed non-serendipitous movies per user.

  In both, NDCG@3 is reported *relative to a random ranking* with user-bootstrap 95% CIs. The SerRec head is evaluated with 5-fold, user-grouped cross-fitting.
- **Model selection.** All hyperparameters, λ and η are chosen on validation only; test is used once. λ/η are chosen at matched accuracy: at most 5% (strict) or 10% (lenient) NDCG@10 loss on validation.
- **An important property of the data.** Each user's judged movies are their *least popular liked* movies (dataset README). Popularity is therefore built into the labels, so we always compare against popularity and unpopularity baselines and control for popularity explicitly.

## Contribution and conclusion
**Contributions**
1. **Explore Mode system.** A NeuMF-pre relevance backbone, a frozen-backbone SerRec serendipity head (relevance scores provably unchanged), three unexpectedness measures and a controllable λ/η re-ranker, with an interactive demo.
2. **Leakage-free evaluation of serendipity on Serendipity-2018.**
   - A global temporal split;
   - two survey protocols, scored relative to random with bootstrap CIs;
   - matched-accuracy selection of λ/η on validation, tested once.
3. **Independent reproduction of SerRec (CIKM 2018), with 20 user splits instead of one.** The method ranking reproduces, but SerRec is statistically indistinguishable from ranking unpopular movies first.
4. **Diagnosis of the popularity confound**, using two controls:
   - a regression showing that the models' apparent serendipity signal disappears once popularity is controlled;
   - a shuffled-history control showing that history-based unexpectedness is not personal on this data.

**Conclusion.**
- On a leakage-free split, a pretrained NeuMF (NeuMF-pre) is a better relevance model than BPR-MF.
- Its representations do "transfer" to serendipity labels, but only to the extent that the labels encode item unpopularity. This is a consequence of how the dataset's survey was built: it asked about each user's least popular liked movies.
- Explore Mode therefore works as a transparent control for diversity, catalogue coverage and long-tail exposure. Offline survey labels from this dataset cannot validate it as a serendipity booster.
- Future work: popularity-controlled serendipity labels, or an online user study.

## Results so far
Full tables are in [results/tables.md](results/tables.md). Everything below comes from the **local subsample** (7,451 users, 14,424 movies, 940K ratings; 1,756 survey pairs, 153 survey users with a positive) unless marked otherwise. The full-data Colab numbers will replace the relevance results once that run finishes.

**RQ1, relevance (tuned on validation, 3 seeds, test after a train+val refit, NDCG@10)**

| Popularity | ItemKNN | BPR-MF | NeuMF | **NeuMF-pre** | RecentPop | NeuMF + recency |
|---|---|---|---|---|---|---|
| 0.074 | 0.105 | 0.106 ± .003 | 0.109 ± .006 | **0.116 ± .006** | 0.153 | 0.162 |

- With matched tuning, **NeuMF-pre beats BPR-MF in all 3 seeds**. The paired user-bootstrap difference is +0.007, +0.013 and +0.012; the last two have CIs that exclude 0. NeuMF from scratch is level with BPR.
- NeuMF-pre also has the best validation score, which is why it is the backbone.
- Recent popularity is very strong, because the split is temporal. Adding a recency term (weight chosen on validation) lifts every model to about 0.16.

**SerRec paper reproduction (Colab, all 10M ratings, 20 user splits), NDCG@3**

| | Random | POP | UNPOP | SerRec (no transfer) | SerRec |
|---|---|---|---|---|---|
| ours | 0.255 ± .008 | 0.045 ± .022 | 0.449 ± .048 | 0.318 ± .044 | 0.469 ± .048 |
| paper (single split, ~33 users) | 0.326 | 0.061 | 0.502 | 0.542 | 0.627 |

- The ranking of the methods reproduces, and POP and UNPOP match closely.
- SerRec beats no-transfer at every k, so transfer helps under the paper's protocol.
- **SerRec is statistically indistinguishable from simply ranking unpopular movies first (UNPOP)** at k = 3–10.
- **How much is one split worth? (200 random user splits)**
  - The paper's POP and UNPOP values sit inside our split-to-split range: 17–22% of single splits reach them.
  - Its SerRec value (0.627) does not: our best single split reaches 0.612, about 2.9 sd above our mean.
  - Measured relative to random, though, the paper's SerRec gain (+0.30) is matched by 5% of our splits. So the paper's result is a favourable single draw, plus unreported protocol differences.
  - SerRec beats UNPOP in only 66% of splits (mean +0.022).
- **Training to convergence is ruled out as the cause.** Pretraining losses were flat by epoch 20, and the SerRec head is fitted to convergence. Training NoTL to convergence (50–73 epochs) leaves it unchanged (0.317 vs 0.318).
- **Sensitivity check: where the assumed negatives come from.** The paper does not say which pool it draws them from. We re-ran the evaluation with negatives drawn from movies the user never rated, which are mostly obscure.
  - The popularity baselines flip: POP 0.045 → 0.369 and UNPOP 0.449 → 0.020 (N@3).
  - SerRec stays at 0.474.
  - So the paper's pattern (POP below random, UNPOP strong) fits *rated* negatives, our default.
  - SerRec's score measures how well it separates the surveyed movies from whichever negatives were sampled, which is a property of how the lists were built. Under the strict protocol, which has no assumed negatives, the gain disappears.

**RQ2, transfer (our pipeline, cross-fitted)**
- Under the SerRec-style protocol the pretrained-feature head clearly beats random (+0.152 N@3, CI +0.09..+0.21), and random frozen features do not (−0.03).
- A 4-feature head *without* NeuMF features does as well (+0.166).
- Under the strict protocol nothing beats random significantly.

**Popularity confound (regression)**
- Under the SerRec-style protocol, the relevance model's rank predicts the label on its own (coefficient −0.32 [−0.43, −0.20]).
- That drops to −0.03 [−0.23, +0.16] once log-popularity is included, while log-popularity stays strong (−0.44).
- So the apparent signal is popularity.

**Unexpectedness D**
- Computing D from a *different* user's history (shuffled control) gives the same survey scores as the user's own history:
  - NeuMF distance, strict protocol: +0.053 shuffled vs +0.051 real;
  - co-occurrence surprisal, SerRec-style protocol: +0.197 shuffled vs +0.165 real.
- So D's survey signal is a property of the item, not of the user.

**RQ3, Explore mode**
- Re-ranking increases catalogue coverage, long-tail share and diversity at a controlled accuracy cost (see `results/figures/beyond_accuracy.png`).
- The (term, η, λ) chosen on validation does **not** improve survey serendipity on test, at either the 5% or the 10% budget, under either protocol.

**Overall takeaway so far.** The serendipity labels in Serendipity-2018 are dominated by item popularity. Once popularity is controlled, neither the learned head nor history-based unexpectedness adds measurable personal signal. That holds both in the paper's own protocol, which we reproduce, and in a leakage-free one. Explore Mode works as a control for diversity, coverage and long-tail exposure, but we cannot show that it increases judged serendipity.

## Remaining work
See `PROGRESS.md` for the full log.
- [ ] Full-data Colab run (`run_full.py`, `run_final.py`), plus the reproduction sensitivity cell (assumed negatives drawn from unrated movies).
- [x] Tuned 3-seed relevance comparison (local): NeuMF-pre > BPR.
- [ ] Final figures and tables from the full-data JSONs, slides and report.

## Deviations and limitations
- **Training choices.** NeuMF uses AdamW with embedding init std 0.1; with Adam+L2 and std 0.01, the GMF branch collapsed. The paper reproduction uses batch 1024 instead of 256 so that it fits a Colab session.
- **Small evaluation set.** Only 153 survey users have a positive, so effects below about 0.05 NDCG@3 cannot be detected.
- **Retrospective, not prospective.** Evaluation uses held-out survey labels, not a live user study. All judged movies were recommended by the original system, which introduces selection bias.
- **Assumed negatives.** In our SerRec-style protocol they come from each user's val/test-window ratings, which the backbone never trained on. That avoids a familiarity leak; the paper does not specify its own pool.

## References
- Pandey, Kotkov, Semenov. *Recommending Serendipitous Items using Transfer Learning* (SerRec), CIKM 2018.
- Kotkov, Konstan, Zhao, Veijalainen. *Investigating Serendipity in Recommender Systems Based on Real User Feedback* (the dataset), SAC 2018.
- Kotkov et al. *Serendipity-oriented greedy algorithm* (SOG), 2018.
- He et al. *Neural Collaborative Filtering*, WWW 2017.
- Rendle et al. *BPR*, UAI 2009; *Neural Collaborative Filtering vs. Matrix Factorization Revisited*, RecSys 2020.
- Ji et al. *A Critical Study on Data Leakage in Recommender System Offline Evaluation*, TOIS 2023.
- Fu et al. *SerenEnhance* (co-occurrence unexpectedness), 2023.
- Zhao et al. *RecBole*, CIKM 2021 (beyond-accuracy metric definitions).

All code is original to this project. Community repositories (NCF, RecBole, Recommenders) were used as conceptual references only.
