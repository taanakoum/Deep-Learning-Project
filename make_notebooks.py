"""Builds the three local notebooks (run from the repo root: python make_notebooks.py). The Colab notebook is built by make_colab.py."""
import nbformat as nbf
def nb(path, cells):
    n = nbf.v4.new_notebook(); n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "m" else nbf.v4.new_code_cell(c[1]) for c in cells]; nbf.write(n, path)
setup = "import sys, os; sys.path.insert(0, '../src'); os.chdir('../src')"
img = lambda *fs: "from IPython.display import Image, display\nfor f in %r:\n    if os.path.exists(f'../results/figures/{f}.png'): display(Image(f'../results/figures/{f}.png'))" % (list(fs),)
nb("notebooks/01_data_preparation.ipynb", [
    ("m", "# 01 Data preparation\nAll survey users + 7,000 extra users (local subsample; the Colab run uses every user). Global-timeline split: "
          "train < 2016-12-30 ≤ val < 2017-03-31 ≤ test (no future leakage). Relevance label: rating ≥ 3.5. "
          "Serendipity label: union of the six SerRec definitions. Survey pairs are removed from the interactions."),
    ("c", setup), ("c", "from data import *\ninter, a, mv, stats = prepare(); save(inter, a, mv, stats); stats")])
nb("notebooks/02_relevance_models.ipynb", [
    ("m", "# 02 Relevance models (RQ1)\n1. `run_tuning.py`: the same validation-only grid for BPR-MF and NeuMF (negatives K, dimension, L2).\n"
          "2. `run_pretrain.py`: GMF/MLP pretraining → NeuMF-pre (He et al. 2017), 3 seeds.\n"
          "3. `run_relevance_final.py`: tuned BPR, NeuMF and NeuMF-pre, 3 seeds, refit on train+val, with POP, RecentPop, ItemKNN, recency hybrids, "
          "the NCF sampled protocol and a paired bootstrap against BPR.\n\nCPU time: tuning is several hours, each relevance seed about 1–2 h."),
    ("c", setup), ("c", "!python run_tuning.py"), ("c", "for s in (42, 123, 2026): get_ipython().system(f'python run_pretrain.py {s}')"),
    ("c", "for s in (42, 123, 2026): get_ipython().system(f'python run_relevance_final.py {s}')"),
    ("c", "!python make_figures.py\n" + img("relevance_subsample", "learning_curves"))])
nb("notebooks/03_serendipity_explore_demo.ipynb", [
    ("m", "# 03 Serendipity transfer (RQ2), Explore Mode (RQ3) and demo\n`run_final.py` takes the chosen backbone (NeuMF-pre, picked on validation) and runs:\n"
          "- the SerRec head on frozen features (5-fold user-grouped cross-fitting);\n"
          "- unexpectedness variants with shuffled-history controls;\n"
          "- the popularity-confound regression;\n"
          "- the Explore sweep F = λR + (1−λ)(ηS + (1−η)D);\n"
          "- matched-accuracy selection and segment analysis.\n\n"
          "Everything is evaluated under both survey protocols: strict (judged movies only) and SerRec-style (+5 assumed negatives per user)."),
    ("c", setup), ("c", "!python run_final.py ../checkpoints/neumf_backbone.pt\n!python make_figures.py\nfrom IPython.display import Markdown; Markdown(open('../results/tables.md', encoding='utf-8').read())"),
    ("c", img("transfer", "tradeoff", "beyond_accuracy")),
    ("m", "## Interactive demo\nScores are computed once; moving the slider only re-ranks the cached scores."),
    ("c", """import demo, ipywidgets as W
from IPython.display import display, clear_output
D = demo.build('../checkpoints/neumf_backbone.pt')
user = W.Dropdown(options=[int(u) for u in D['users']], description='user')
lam = W.FloatSlider(value=0.7, min=0, max=1, step=0.1, description='relevance weight')
term = W.Dropdown(options=list(demo.TERMS), description='explore term'); out = W.Output()
def show(_=None):
    with out:
        clear_output(); r = list(D['users']).index(user.value); print('Favourite genres:', demo.favourite_genres(D, user.value))
        for name, l in (('Conventional (lambda=1)', 1.0), (f'Explore (lambda={lam.value:.1f})', lam.value)):
            print('\\n' + name)
            for k, (t, g, R, S, Dc, c) in enumerate(demo.recommend(D, r, l, term.value), 1):
                print(f' {k}. {t} [{g}]  R={R:.2f} S={S:.2f} D_cooc={Dc:.2f} #likes={c}')
for w in (user, lam, term): w.observe(show, 'value')
display(user, lam, term, out); show()""")])
print("notebooks written")
