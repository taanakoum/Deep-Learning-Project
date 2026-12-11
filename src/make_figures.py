"""Final figures + markdown tables, generated only from results/*.json."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from utils import ROOT, load_config
R = ROOT / "results"; F = ROOT / "figures"; F.mkdir(exist_ok=True); J = lambda n: json.load(open(R / n))
rel, seeds, exp, v2, fin = J("relevance_training.json"), J("seeds.json"), J("experiments.json"), J("v2.json"), J("final.json")
pre = {s: J(f"pretrain_s{s}.json") for s in (42, 123, 2026)}; LAMS = load_config()["exploration"]["lambda_values"]
def ms(vals): return float(np.mean(vals)), float(np.std(vals))
rows = {"Popularity": [exp["test"]["Popularity@1.0"]], "RecentPop (val-window counts)": [v2["RecentPop_test"]],
        "BPR-MF": [rel["bpr_lr0.003"]["test"]] + [seeds[f"bpr_seed{s}"]["test"] for s in (123, 2026)],
        "NeuMF (from scratch)": [rel["neumf_lr0.003"]["test"]] + [seeds[f"neumf_seed{s}"]["test"] for s in (123, 2026)]}
for k, nm in (("gmf", "GMF"), ("mlp", "MLP"), ("neumf_pre_sgd", "NeuMF-pre (SGD fine-tune)"), ("neumf_pre_adamw", "NeuMF-pre (AdamW fine-tune)")):
    rows[nm] = [pre[s][k]["test"] for s in pre]
valrows = {"BPR-MF": [rel["bpr_lr0.003"]["val"]["ndcg"]] + [seeds[f"bpr_seed{s}"]["val"]["ndcg"] for s in (123, 2026)],
           "NeuMF (from scratch)": [rel["neumf_lr0.003"]["val"]["ndcg"]] + [seeds[f"neumf_seed{s}"]["val"]["ndcg"] for s in (123, 2026)]}
for k, nm in (("gmf", "GMF"), ("mlp", "MLP"), ("neumf_pre_sgd", "NeuMF-pre (SGD fine-tune)"), ("neumf_pre_adamw", "NeuMF-pre (AdamW fine-tune)")):
    valrows[nm] = [pre[s][k]["val"]["ndcg"] for s in pre]
T = ["## Relevance (test, 500 users; mean ± sd over seeds 42/123/2026; baselines deterministic)", "| model | val NDCG@10 | test NDCG@10 | test Recall@10 | test HR@10 |", "|---|---|---|---|---|"]
for nm, v in rows.items():
    n, r, h = ms([x["ndcg"] for x in v]), ms([x["recall"] for x in v]), ms([x["hr"] for x in v]); vv = valrows.get(nm)
    T.append(f"| {nm} | {'%.4f ± %.4f' % ms(vv) if vv else '–'} | {n[0]:.4f} ± {n[1]:.4f} | {r[0]:.4f} ± {r[1]:.4f} | {h[0]:.3f} ± {h[1]:.3f} |")
fig, ax = plt.subplots(figsize=(8, 3.6)); names = list(rows); x = np.arange(len(names))
m_ = [ms([v["ndcg"] for v in rows[n]]) for n in names]; ax.bar(x, [a for a, _ in m_], yerr=[b for _, b in m_], capsize=3, color="C0")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8); ax.set_ylabel("test NDCG@10"); ax.set_title("Relevance (3 seeds)")
plt.tight_layout(); plt.savefig(F / "fig3_relevance.png", dpi=130); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for k, lab in (("gmf", "GMF"), ("mlp", "MLP"), ("neumf_pre_adamw", "NeuMF-pre")):
    h = pre[42][k]["history"]; ax[0].plot([e["loss"] for e in h], label=lab); ax[1].plot([e["val_ndcg"] for e in h], label=lab)
for k, lab in (("neumf_lr0.003", "NeuMF scratch"), ("bpr_lr0.003", "BPR")):
    h = rel[k]["history"]; ax[1].plot([e["val_ndcg"] for e in h], "--", label=lab)
ax[0].set_title("train loss (BCE)"); ax[1].set_title("val NDCG@10"); ax[1].legend(fontsize=7); plt.tight_layout(); plt.savefig(F / "fig2_learning_curves.png", dpi=130); plt.close()
# transfer
tr = fin["transfer"]; T += ["", "## Transfer (RQ2): cross-fitted heads, both survey protocols", "| features | strict AP | strict N@3 vs random (CI) | SerRec-style AP | SerRec-style N@3 vs random (CI) |", "|---|---|---|---|---|"]
for nm in tr["strict"]:
    s, r = tr["strict"][nm], tr["serrec"][nm]
    T.append(f"| {nm} | {s['ap']:.3f} | {s['vs_random']:+.3f} ({s['ci'][0]:+.3f}..{s['ci'][1]:+.3f}) | {r['ap']:.3f} | {r['vs_random']:+.3f} ({r['ci'][0]:+.3f}..{r['ci'][1]:+.3f}) |")
T.append(f"\nPrevalence: strict {tr['strict']['pretrained z']['prevalence']:.3f}, SerRec-style {tr['serrec']['pretrained z']['prevalence']:.3f}.")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); nms = list(tr["strict"]); x = np.arange(len(nms))
for j, p in enumerate(("strict", "serrec")):
    v = [tr[p][n]["vs_random"] for n in nms]; e = np.array([[tr[p][n]["vs_random"] - tr[p][n]["ci"][0], tr[p][n]["ci"][1] - tr[p][n]["vs_random"]] for n in nms]).T
    ax[j].bar(x, v, yerr=e, capsize=3); ax[j].axhline(0, c="k", lw=.8); ax[j].set_xticks(x); ax[j].set_xticklabels(nms, rotation=25, ha="right", fontsize=7)
    ax[j].set_title(f"{p} protocol: N@3 minus random"); 
plt.tight_layout(); plt.savefig(F / "fig4_transfer.png", dpi=130); plt.close()
# unexpectedness ablation
sp = fin["spearman"]; lab = {"Dn": "NeuMF cosine", "Db": "BPR cosine", "Dg": "genre", "Dc": "co-occ. surprisal"}
T += ["", "## Unexpectedness vs survey answers (Spearman; partial = controlling log-popularity; all retained survey pairs, descriptive)", "| D | rho(s5) | partial(s5) | rho(s8) | partial(s8) | rho(logpop) |", "|---|---|---|---|---|---|"]
for k in sp: T.append(f"| {lab[k]} | {sp[k]['s5']['rho']:.3f} | {sp[k]['s5']['partial_pop']:.3f} | {sp[k]['s8']['rho']:.3f} | {sp[k]['s8']['partial_pop']:.3f} | {sp[k]['rho_logpop']:.3f} |")
fig, ax = plt.subplots(figsize=(7, 3.4)); x = np.arange(len(sp)); w = .2
for j, (c, kind) in enumerate([("s5", "rho"), ("s5", "partial_pop"), ("s8", "rho"), ("s8", "partial_pop")]):
    ax.bar(x + (j - 1.5) * w, [sp[k][c][kind] for k in sp], w, label=f"{c} {kind}")
ax.set_xticks(x); ax.set_xticklabels([lab[k] for k in sp]); ax.axhline(0, c="k", lw=.8); ax.legend(fontsize=7); ax.set_title("Unexpectedness vs survey (Spearman)")
plt.tight_layout(); plt.savefig(F / "fig6_unexpectedness.png", dpi=130); plt.close()
# scorers per protocol
for p in ("strict", "serrec"):
    sc = fin[p]["scorers"]; T += ["", f"## Survey ranking, {p} protocol ({fin[p]['n_users']} users with a positive; random N@3 = {fin[p]['random']['3']:.3f})", "| scorer | N@3 | vs random (95% CI) | N@10 |", "|---|---|---|---|"]
    for nm, v in sc.items(): T.append(f"| {nm} | {v['ndcg3']['ndcg']:.3f} | {v['ndcg3']['vs_random']:+.3f} ({v['ndcg3']['ci'][0]:+.3f}..{v['ndcg3']['ci'][1]:+.3f}) | {v['ndcg10']['ndcg']:.3f} |")
# trade-off
fc = fin["full_catalog"]["test"]; combos = sorted({k.split("@")[0] for k in fc})
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for j, p in enumerate(("strict", "serrec")):
    for c in combos:
        ax[j].plot([fc[f"{c}@{l}"]["ndcg"] for l in LAMS], [fin[p]["explore"][f"{c}@{l}"]["ndcg3"]["ndcg"] for l in LAMS], "o-", ms=3, label=c)
    ax[j].axhline(fin[p]["random"]["3"], ls=":", c="gray", label="random"); ax[j].set_xlabel("full-catalog test NDCG@10"); ax[j].set_ylabel("survey N@3"); ax[j].set_title(f"{p} protocol (points: lambda 1.0 -> 0.0)")
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(F / "fig5_tradeoff.png", dpi=130); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for c in combos:
    for j, m in enumerate(("coverage", "tail", "ild")): ax[j].plot(LAMS, [fc[f"{c}@{l}"][m] for l in LAMS], "o-", ms=3, label=c)
for j, m in enumerate(("ItemCoverage@10", "Tail%@10 (least popular 10%)", "genre ILD@10")): ax[j].set_title(m); ax[j].set_xlabel("lambda"); ax[j].invert_xaxis()
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(F / "fig7_beyond_accuracy.png", dpi=130); plt.close()
T += ["", "## Explore sweep (test relevance users: full-catalog cost; survey: N@3 vs random)", "| setting | NDCG@10 | Recall@10 | ILD@10 | Coverage@10 | Tail%@10 | strict N@3 Δrand | SerRec N@3 Δrand |", "|---|---|---|---|---|---|---|---|"]
for c in combos:
    for l in LAMS:
        k = f"{c}@{l}"; f_ = fc[k]
        T.append(f"| {k} | {f_['ndcg']:.4f} | {f_['recall']:.4f} | {f_['ild']:.3f} | {f_['coverage']:.3f} | {f_['tail']:.3f} | {fin['strict']['explore'][k]['ndcg3']['vs_random']:+.3f} | {fin['serrec']['explore'][k]['ndcg3']['vs_random']:+.3f} |")
T += ["", "## Pre-registered lambda selection (validation: survey val-split users, relevance val users, 5% budget)"]
for c, v in fin["lambda_selection"].items(): T.append(f"- {c}: feasible {v['feasible']}, chosen {v['chosen']}")
seg = fin["segments"]; T += ["", f"## Segment analysis, strict protocol (median historical genre-ILD {seg['median_hist_ild']:.3f})", "| segment | setting | N@3 | vs random (CI) | n |", "|---|---|---|---|---|"]
for sg, d in seg["results"].items():
    for k, v in d.items(): T.append(f"| {sg} | {k} | {v['ndcg']:.3f} | {v['vs_random']:+.3f} ({v['ci'][0]:+.3f}..{v['ci'][1]:+.3f}) | {v['n']} |")
(R / "tables.md").write_text("\n".join(T), encoding="utf-8"); print("figures + tables written")
