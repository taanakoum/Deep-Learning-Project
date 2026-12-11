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
