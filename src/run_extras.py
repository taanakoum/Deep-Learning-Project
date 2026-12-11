import json, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from utils import *; from data import load_processed
from models import NeuMF; from serrec import *
cfg = load_config(); inter, a, mv = load_processed(); N, M = int(inter.u.max()) + 1, int(inter.i.max()) + 1
a = a.reset_index(drop=True); y = a.y_ser.values; sp = a.survey_split.values; F = ROOT / "figures"; F.mkdir(exist_ok=True)
def ap_for(model):
    for p in model.parameters(): p.requires_grad = False
    Z = encode_pairs(model.eval(), a.u.values, a.i.values); h, _, _ = train_head(Z, y, sp, cfg)
    with torch.no_grad(): s = h(Z).numpy()
    return s
rs = []
for sd in range(5):
    set_seed(1000 + sd); rs.append(average_precision_score(y[sp == "test"], ap_for(NeuMF(N, M, 16, 32, 0.1))[sp == "test"]))
m = NeuMF(N, M, 16, 32, 0.1); m.load_state_dict(torch.load(ROOT / "checkpoints/neumf.pt")); s = ap_for(m)
t = sp == "test"; rng = np.random.RandomState(0); bs = []
users = a.u.values[t]; uu = np.unique(users)
for _ in range(500):
    pick = rng.choice(uu, len(uu)); idx = np.concatenate([np.where(users == u)[0] for u in pick])
    yy = y[t][idx]
    if yy.sum(): bs.append(average_precision_score(yy, s[t][idx]))
ex = dict(random_ap_test=rs, random_mean=float(np.mean(rs)), random_sd=float(np.std(rs)), pretrained_ap_test=float(average_precision_score(y[t], s[t])),
          pretrained_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], prevalence=float(y[t].mean()))
(ROOT / "results/transfer_control.json").write_text(json.dumps(ex)); print(ex)
# figures
rel = json.load(open(ROOT / "results/relevance_training.json")); ser = json.load(open(ROOT / "results/serrec.json")); exp = json.load(open(ROOT / "results/experiments.json"))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].hist(a.rating, bins=10); ax[0].set_title("Survey ratings")
ax[1].bar(["neg", "pos"], [(y == 0).sum(), (y == 1).sum()]); ax[1].set_title("Serendipity labels (retained)")
st = json.load(open(ROOT / "data/processed/stats.json")); ax[2].bar(["total", "kept"], [st["survey_pairs_total"], st["survey_pairs_kept"]]); ax[2].set_title(f"Coverage {st['survey_coverage']:.1%}")
plt.tight_layout(); plt.savefig(F / "fig1_dataset.png", dpi=130); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for k in ("bpr_lr0.003", "neumf_lr0.003"):
    h = rel[k]["history"]; ax[0].plot([x["loss"] for x in h], label=k); ax[1].plot([x["val_ndcg"] for x in h], label=k)
ax[0].set_title("train loss"); ax[1].set_title("val NDCG@10"); ax[1].legend(); plt.tight_layout(); plt.savefig(F / "fig2_learning_curves.png", dpi=130); plt.close()
T = exp["test"]; names = ["Popularity", "InvPopularity", "BPR-MF", "NeuMF"]
fig, ax = plt.subplots(figsize=(5.5, 3.4)); w = .38; x = np.arange(4)
ax.bar(x - w / 2, [T[f"{n}@1.0"]["ndcg"] for n in names], w, label="NDCG@10"); ax.bar(x + w / 2, [T[f"{n}@1.0"]["recall"] for n in names], w, label="Recall@10")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=15); ax.legend(); plt.tight_layout(); plt.savefig(F / "fig3_relevance.png", dpi=130); plt.close()
fig, ax = plt.subplots(figsize=(4.8, 3.6))
for k, c in (("pretrained", "C0"), ("random_frozen", "C1")):
    pr, rc = ser[k]["pr_test"]; ax.plot(rc, pr, c, label=f"{k} AP={ser[k]['ap_test']:.3f}")
ax.axhline(ser["pretrained"]["prev_test"], ls=":", c="gray", label="prevalence"); ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.legend(); plt.tight_layout(); plt.savefig(F / "fig4_transfer_pr.png", dpi=130); plt.close()
lams = cfg["exploration"]["lambda_values"]; fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for sidx, split in enumerate(("val", "test")):
    for c in ("GenreExplore", "EmbeddingExplore", "SerRec+Explore"):
        A = [exp[split][f"{c}@{l}"]["ndcg"] for l in lams]; S = [exp[split][f"{c}@{l}"]["surv_ndcg3"] for l in lams]
        axs[sidx].plot(A, S, "o-", label=c)
    axs[sidx].set_xlabel("relevance NDCG@10"); axs[sidx].set_ylabel("survey NDCG@3"); axs[sidx].set_title(f"{split}: trade-off over lambda")
axs[0].legend(); plt.tight_layout(); plt.savefig(F / "fig5_tradeoff.png", dpi=130); plt.close()
sp_ = exp["spearman"]; fig, ax = plt.subplots(figsize=(5, 3.4)); x = np.arange(3)
ax.bar(x - w / 2, [sp_[k]["s5"] for k in sp_], w, label="s5"); ax.bar(x + w / 2, [sp_[k]["s8"] for k in sp_], w, label="s8")
ax.set_xticks(x); ax.set_xticklabels(list(sp_)); ax.set_title("Spearman(D, survey)"); ax.legend(); plt.tight_layout(); plt.savefig(F / "fig6_ablation_distance.png", dpi=130)
