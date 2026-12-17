# Explore Mode — Progress Tracker
Rules: small testable tasks; commit only after verification (no Claude co-author per user); update this file after each task.
Model policy: Sonnet default; escalate to Opus/Fable for planning/complex.

## Tasks
- [x] T0 Scaffold repo, config.yaml, requirements, git init (not yet committed)
- [x] T1 Download + audit (verified: 9,997,850 ratings, 2150 answers, 277 positives)
- [x] T2 data.py (users 7451, items 14424, 940K interactions, survey coverage 81.7%, 244 pos kept; split by user 1052/257/447; no leakage, verified)
- [ ] T3 metrics.py + popularity baselines (unit tests)
- [ ] T4 models.py (BPR-MF, NeuMF) shape/param tests
- [ ] T5 train.py: BPR + NeuMF training (checkpoint, early stop)
- [ ] T6 serrec.py: frozen head + random-feature control
- [ ] T7 exploration.py: D (emb/genre), Explore scoring, lambda sweep
- [ ] T8 evaluation + ablations + Spearman s5/s8
- [ ] T9 notebooks (4) + figures + ipywidgets demo
- [ ] T10 README/report notes

## Log
- 2026-12-11: T0 done. T1 BLOCKED: TLS cert verification fails for files.grouplens.org (Python, curl, PowerShell). Not bypassing verification without user approval. Deps installed (torch CPU-only; MX450 GPU not usable by this build).
- T3/T4 done+tested (tests/). T5 done: BPR & NeuMF trained, 15s/epoch CPU. validation_users raised 300->1000 (only 718 eligible) because 300 was too noisy. lr in {0.001,0.003} picked by val NDCG. Honest finding: NeuMF ~ BPR ~ close to popularity on this hard temporal split (val NDCG ~0.05-0.066); noisy, report as-is, consider extra seeds.
- T6 done (src/serrec.py, run_serrec.py): 25 trainable params verified. AP test: pretrained 0.125, random-frozen 0.141, prevalence 0.123 -> NO transfer benefit on test (n=447, 55 pos; very noisy). Features standardised w/ train stats (documented deviation). Report honestly; add multi-seed control + bootstrap CI.
- T7 exploration.py written (centroids, emb/genre distance, normalize, explore modes), unit-checked.
- BUG FIXED: NeuMF GMF embeddings collapsed to ~1e-38 (std0.01 init + Adam coupled L2). Now init std0.1 + AdamW (decoupled). Documented deviation from spec "Adam".
- T5 redone: val NDCG@10 BPR(lr.003)=0.076, NeuMF(lr.003)=0.077; test BPR 0.100 vs NeuMF 0.086 (500 users; POP 0.074). NeuMF does NOT beat BPR on test.
- T6 redone: AP test pretrained 0.108 vs random-frozen 0.141 (prev 0.123): no transfer benefit.
- T7/T8 done (run_experiments.py -> results/experiments.json, main_table.csv). Spearman(D, s5): NeuMF 0.18, BPR 0.12, genre 0.09 (s8: .14/.08/.04). lambda* none satisfying 5% budget with serendipity gain for Genre & SerRec+Explore (report as null result).
- T9 done (figures, 4 notebooks generated, demo code verified by script exec; nbconvert unavailable). T10 README done. Remaining optional: extra seeds, augmented head.
- Extra seeds done (BPR .098, NeuMF .085 test NDCG@10; RecentPop .149). Opus diagnosis: head undertrained, survey NDCG@3 near chance (n small, selection bias), temporal drift. run_v2.py implements LBFGS head + cross-fit + random baseline; README revised. Transfer not demonstrated (CI includes 0).
- SOG-inspired greedy baseline added (run_sog.py): lam=.8 ILD .62->.76 at NDCG .086->.083. README related-work/positioning added.
- Read dataset README + SerRec + SOG PDFs. Key: survey items = user's 5 least-popular liked movies; SerRec uses assumed negatives; SOG includes unpopularity. run_v3.py: SerRec-style protocol (leak-free assumed negs). Transfer works there but equals popularity signal; no lambda meets 5% budget with gain. README second revision written.

## Phase 2 plan (after reviewing all provided repos/papers, 2026-12-11)
Evidence used: NCF repos (guoyang9, hexiangnan, yihong-chen: NeuMF-from-scratch < NeuMF-pretrained by ~0.02 HR@10; pretrain GMF+MLP, 0.5-blend head, SGD fine-tune), RecBole (NDCG idcg=min(|T|,k) = ours; ItemCoverage, TailPercentage), Recommenders (novelty -log2 p, serendipity proxy is circular -> survey labels stay primary), SerenEnhance (unexpectedness = popularity-smoothed co-occurrence surprisal -log mean_x p(i|x)), Ji et al. leakage (global timeline split = ours; stats from train only), Sun et al. field study (exploration preference differs by user segment; small effects). Auralist not retrievable.
- [ ] P1 NeuMF-pre: pretrain GMF & MLP separately, init NeuMF (0.5 blend), SGD fine-tune; compare to NeuMF-end & BPR (3 seeds if promising)
- [ ] P2 D_cooc: SerenEnhance-style co-occurrence surprisal unexpectedness (train-only, own-user contribution removed); Spearman vs s5/s8; strict + SerRec protocols; as Explore D
- [ ] P3 Beyond-accuracy (ItemCoverage@10, Tail%@10) for Explore sweep + diversity-segment analysis (narrow vs broad users)
- [ ] P4 Consolidated report README, final figures, notebooks + demo updated

## Phase 2b (merged with external review plan: matched tuning, refit, recency, NCF protocol, strong baselines)
- [x] train.py: explicit per-batch embedding L2 (Rendle et al. 2020), K/epochs/patience overrides, train+val refit mode (tests/test_train_options.py)
- [x] baselines.py: ItemKNN (train-only cosine), recent counts, NCF leave-latest-out protocol (100 sampled negatives)
- [x] F0 run_tuning.py (finished; BPR K4/d32, NeuMF K4/d16/L2 0): same sequential grid for BPR & NeuMF (K, dim, L2), 40 ep / patience 5, val only
- [ ] F1 NeuMF-pre seeds (running, untuned config) + NeuMF-pre on tuned config
- [ ] F2/F3/F4/F5 run_relevance_final.py: 3 seeds, val-selected epochs, train+val refit for test, RecentPop, hybrid (logit + beta*log1p(recent), beta on val), ItemKNN, NCF-protocol column, paired bootstrap NeuMF-BPR
- [ ] Backbone choice by val -> run_final.py (train-only backbone for survey work: a refit model would have trained on the assumed-negative window)
- Skipped: F6 data-scale rerun (20K users) - cost; embedding-dropout grid.

## Phase 2c: Colab full-data runs (user runs on GPU)
- [x] repro_serrec.py: paper-faithful SerRec reproduction (all 10M ratings, GMF8/MLP[64,32,16,8], 4 neg, frozen backbone + output-layer tuning, 5 assumed neg/user, 75/25 USER split, NDCG@1-10; 20 random splits for variability). Found: the paper's NDCG@1 values are multiples of 1/33, i.e. a per-user metric over ~33 test users, so the split is by user. CPU smoke test (200K rows, 1 epoch): Random .254, POP .033, UNPOP .437, SerRec .458, NoTL .298 (paper .326/.061/.502/.627/.542).
- [x] run_full.py + config_full.yaml: our pipeline on all users (>=5 train ratings), GMF32/MLP64, K=4; leakage-free global split; laxer evaluation = NCF sampled protocol (1 vs 100 negatives, all eligible users) + full-catalog on 2,000-user samples; backbone picked on val. CPU smoke test passed (incl. run_final.py).
- [x] notebooks/colab_full_run.ipynb + colab/explore_mode_bundle.zip (make_colab.py). Results persist to Drive; download results_full.zip -> put in results_full/ locally (don't overwrite results/).
- [x] Colab Part A done: repro N@3 Random .255 POP .045 UNPOP .449 SerRec .469 NoTL .318 (20 user splits; paper .326/.061/.502/.627/.542). Ordering and POP/UNPOP reproduce; SerRec ~= UNPOP at every k>=3.
- [x] run_full.py resume after Colab disconnects (skips finished models).
- [ ] User: Colab Part B (run_full, run_final) + A2 sensitivity cell; download results_full.zip.

## Day 1 (2-day finish plan; evaluation made laxer but valid per user: SerRec-style protocol co-primary, 5% and 10% budgets)
- [x] analysis.py: H1 logit (R percentile + log-pop, user-cluster bootstrap), shuffled-history derangement control, KNN distance, Pareto front
- [x] serrec.py pos_weight {sqrt, inverse, none}; run_final: Dk, shuffled controls, H1, eta sweep, 8-feature head, AUROC, matched-accuracy selection (both protocols x 2 budgets), Pareto fronts
- [x] BUG FIX: survey-user mask was test-split (train+val seen) -> SerRec-style assumed negatives from the val window were normalised to 0 and ranked last, inflating Explore under that protocol. Now train-seen mask.
- [x] tests/test_day1.py: freezing/relevance invariance (<1e-6), leakage invariants (time cutoffs, survey pairs not in interactions, targets unseen), helper toys
- [x] repro_serrec.py evaluate [n] [rated|unrated] + share of splits reaching the paper's N@3; Colab A2 cell
- [x] Local run_final (subsample, NeuMF-pre s42): invariants OK. Findings: shuffled-history D ~= real D (D NeuMF strict +.053 vs +.051; cooc serrec +.197 vs +.165) -> D's survey signal is item-level, not personal. H1 serrec: R_pct -0.32 alone -> -0.03 [-.23,.16] once log-pop controlled (log-pop -0.44); strict: nothing significant. pos_weight=inverse raises AUC (serrec .628 vs .525) but not N@3. Matched-accuracy (val-selected) gives no test gain at 5% or 10%.
- [ ] Day 2: full-data run_final from Colab, make_figures, consolidated README report, notebooks/demo, final commit

## Repo cleanup for sharing (2026-12-11)
- [x] Removed superseded scripts (run_relevance, run_seeds, run_serrec, run_experiments, run_extras, run_v2, run_v3, run_sog), their results JSONs and old figures; removed the unused minibatch head (serrec.train_head) and config section. All still in git history.
- [x] make_figures.py rewritten: reads only current JSONs (relevance_final, pretrain, full_relevance, repro_serrec, final), takes a results dir, writes results/tables.md + results/figures/
- [x] Notebooks consolidated to 01 data / 02 relevance / 03 serendipity+explore+demo (+ Colab); demo verified (lists differ at lambda<1); all tests pass
- [x] README rewritten for teammates (layout, setup, how to run, evaluation design, results so far, limitations)
- [x] F1-F5 run_relevance_final.py seeds 42/123/2026 (test refit NDCG@10): BPR .106, NeuMF .109, NeuMF-pre .116 (paired vs BPR +.007/+.013/+.012, 2 of 3 CIs exclude 0), RecentPop .153, hybrids ~.16. RQ1 answered positively for NeuMF-pre.
- [x] Streamlit demo app/streamlit_app.py (plan step 11): sliders lambda/eta/D measure/unpopularity, per-movie R/S/D + genre/popularity explanation, list comparison metrics; demo.py caches all scores (pickle) so sliders never call the model. Verified headless with streamlit AppTest: no exceptions; lambda=1 -> 10/10 overlap with conventional; median likes 610 -> 3 as lambda 1 -> 0.
- [x] README: contribution + conclusion section, demo instructions

## Ruche (Colab GPU quota expired before Part B finished; 2026-12-12)
- [x] slurm/env.sh, job.sbatch (BAD GPU NODE check, --export=NONE, logs/), run_all.sh (gpucheck -> full -> final -> demo cache, + optional A2; afterok + kill-on-invalid-dep; --exclude, --no-check), status.sh, collect.sh; scripts/pack_for_ruche.sh; requirements-ruche.txt; .gitattributes LF; src/gpu_check.py. Lessons taken from the HMM-model RUCHE_RUNBOOK + ruche-runs skill.
- [x] demo cache per config (demo_cache_<config>_40.pkl), stored without pandas objects so the Ruche cache runs the app on the laptop with no data/model
- [x] RUCHE_RUNBOOK.md: Colab extraction, upload, env, submit, monitor, troubleshoot, collect, figures, Streamlit
- [ ] User: push repo, extract Colab artifacts, run the chain on Ruche, download explore_results.tar.gz
- [x] A2 (laptop): assumed negatives from UNRATED movies: POP .369 / UNPOP .020 / SerRec .474 / NoTL .238 / Random .255 (N@3, 20 splits). Paper's POP<Random, UNPOP strong pattern matches RATED negatives (our default). SerRec adapts to whichever negatives are sampled -> its gain measures survey-vs-assumed-negative separation (list-construction artefact); strict protocol shows no gain.
- [x] repro_serrec.py: run TAG (checkpoints/repro_TAG, results suffix), REPRO_NOTL_CONVERGE, REPRO_SKIP_NOTL; Ruche jobs ex-repro256 (pretrain batch 256 as in the paper) -> ex-repro256-eval. Smoke-tested locally (tagged dirs, original repro ckpts untouched).
- [ ] Running on laptop: NoTL-to-convergence (20 splits) and 200-split luck analysis (SerRec/UNPOP/POP/Random)
- [x] NoTL trained to convergence (50-73 epochs, median 57, vs 20): N@3 0.317 +- 0.039 vs 0.318 at 20 epochs -> convergence does not explain the NoTL gap to the paper (0.542).
- [x] 200 splits (NoTL skipped): SerRec N@3 .475+-.053, max .612, 0/200 >= paper .627 (z +2.9); POP/UNPOP paper values within range (22%/18% of splits); SerRec-Random >= paper's +.301 in 5% of splits; SerRec>UNPOP in 66% (mean +.022).

## 2026-12-12 — Ruche full-data runs collected
- [x] Ruche chain completed (gpucheck, full, final, demo, repro256, repro256-eval); results in `results_full/`.
- [x] Full data: BPR 0.119 > GMF 0.115 > NeuMF-pre 0.112 > NeuMF 0.106 (test NDCG@10, 1 seed, subsample-tuned hyperparameters).
- [x] Batch 256 reproduction: SerRec 0.466 (vs 0.469 at batch 1024); batch size ruled out.
- [x] Strict protocol on full data: pretrained z +0.053 (CI > 0); Dn +0.061 vs shuffled +0.011 → a small personal signal. H1 confound confirmed under the SerRec-style protocol.
- [x] Matched accuracy (λ=0.9, Dn): better than plain NeuMF but not significant.
- [x] Tables/figures regenerated; README updated; full-data Streamlit demo verified headless.
- [x] Report (report/main.pdf).
- [x] Slides: presentation/ExploreMode_presentation.pptx (12 slides, Mohammad 1-6, Dana 7-12, speaker notes; built by presentation/build_slides.js with pptxgenjs).
- [ ] Demo rehearsal.
- [x] Demo screenshots (full-data model) in `docs/demo/`; README: demo, models/weights table, figure gallery.
- [x] CVPR-template report source in `report/` (main.tex, main.bib, cvpr kit files, figs/). Structure and citations checked.
- [x] report/main.pdf compiled (Tectonic): 5 body pages + references page; authors Mohammad Taan Al Akoum, Dana Saad. Local .venv (CPU torch + requirements) verified with all tests.
