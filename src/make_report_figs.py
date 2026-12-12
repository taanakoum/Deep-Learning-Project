"""Column-width figures for the CVPR report (report/figs/). Reads the full-data results.
Usage: python make_report_figs.py [RESULTS_DIR]   (default ../results_full/results)"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_full" / "results"
OUT = ROOT / "report" / "figs"; OUT.mkdir(parents=True, exist_ok=True)
fin = json.loads((R / "final.json").read_text())
fc = fin["full_catalog"]["test"]
LAMS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.0]
# validated categorical palette (dataviz reference slots 1-3); markers give a second encoding
SERIES = [("R+(S+Dn)/2", "$(S+$Dn$)/2$", "#257de0", "o"),
          ("R+(S+Dc)/2", "$(S+$Dc$)/2$", "#f47230", "s"),
          ("R+U", "$U$", "#00b894", "^")]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6})

def line(ax, ys, col, mk, lab=None):
    ax.plot(LAMS, ys, color=col, marker=mk, ms=4, label=lab)

def explore(p, c, l): return fin[p]["explore"][f"{c}@{l}"]["ndcg3"]["vs_random"]

def pair(panels, fname, titles, zero=None):
    """Two side-by-side panels with a shared one-row legend on top (same size for every report figure)."""
    fig, axs = plt.subplots(1, 2, figsize=(3.35, 1.95), sharex=True)
    for c, lab, col, mk in SERIES:
        for ax, f in zip(axs, panels): line(ax, [f(c, l) for l in LAMS], col, mk, lab)
    for ax, t in zip(axs, titles): ax.set_title(t, loc="left"); ax.set_xlabel(r"$\lambda$")
    axs[0].invert_xaxis()
    if zero is not None:
        axs[zero].axhline(0, color="#666666", ls=":", lw=1)
        axs[zero].text(0.45, -0.003, "random", color="#666666", fontsize=6.5, va="top")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.8); fig.savefig(OUT / fname, dpi=300); plt.close(fig)
    return axs

# Fig A: what the slider costs (relevance) and buys (judged serendipity, strict protocol)
fig_axes = pair([lambda c, l: fc[f"{c}@{l}"]["ndcg"], lambda c, l: explore("strict", c, l)], "fig_tradeoff.png",
                ["Cost: NDCG@10", r"Gain: N@3 $-$ random"], zero=1)
# Fig B: beyond-accuracy effects
pair([lambda c, l: fc[f"{c}@{l}"]["coverage"], lambda c, l: fc[f"{c}@{l}"]["tail"]], "fig_beyond.png",
     ["ItemCoverage@10", "Tail%@10 (long tail)"])
print("written", OUT / "fig_tradeoff.png", OUT / "fig_beyond.png")
