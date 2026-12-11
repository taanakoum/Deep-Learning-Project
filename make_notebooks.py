import nbformat as nbf
def nb(path, cells):
    n = nbf.v4.new_notebook(); n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "m" else nbf.v4.new_code_cell(c[1]) for c in cells]; nbf.write(n, path)
setup = "import sys, os; sys.path.insert(0, '../src'); os.chdir('../src')"
img = lambda *fs: "from IPython.display import Image, display\nfor f in %r: display(Image(f'../figures/{f}.png'))" % (list(fs),)
nb("notebooks/01_data_preparation.ipynb", [("m", "# 01 Data preparation\nUser subsampling (all survey users + 7,000), global-timeline split (train < 2016-12-30 <= val < 2017-03-31 <= test), relevance labels (rating >= 3.5), serendipity labels (union of six SerRec definitions), coverage audit."),
    ("c", setup), ("c", "from data import *\ninter, a, mv, stats = prepare(); save(inter, a, mv, stats); stats"), ("c", img("fig1_dataset"))])
nb("notebooks/02_relevance_training.ipynb", [("m", "# 02 Relevance models\nBPR-MF and NeuMF from scratch (lr in {0.001, 0.003} on validation), extra seeds, and NeuMF-pre (GMF/MLP pretraining, He et al. 2017)."),
    ("c", setup), ("c", "!python run_relevance.py\n!python run_seeds.py"), ("c", "for s in (42, 123, 2026): get_ipython().system(f'python run_pretrain.py {s}')"), ("c", img("fig2_learning_curves", "fig3_relevance"))])
nb("notebooks/03_serendipity_training.ipynb", [("m", "# 03 SerRec transfer head\nFrozen backbone, 25-parameter logistic head fitted to convergence (LBFGS, L2 chosen on validation); cross-fitted evaluation under strict and SerRec-style protocols (see run_final.py)."),
    ("c", setup), ("c", "!python run_v2.py"), ("c", img("fig4_transfer"))])
nb("notebooks/04_experiments_demo.ipynb", [("m", "# 04 Final experiments and Explore Mode demo"), ("c", setup),
    ("c", "!python run_final.py ../checkpoints/neumf_backbone.pt\n!python make_figures.py\nfrom IPython.display import Markdown; Markdown(open('../results/tables.md', encoding='utf-8').read())"),
    ("c", img("fig5_tradeoff", "fig6_unexpectedness", "fig7_beyond_accuracy")),
    ("m", "## Interactive demo (scores cached once; slider moves only re-rank)"),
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
