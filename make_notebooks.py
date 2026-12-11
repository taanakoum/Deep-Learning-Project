import nbformat as nbf
def nb(path, cells):
    n = nbf.v4.new_notebook(); n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "m" else nbf.v4.new_code_cell(c[1]) for c in cells]
    nbf.write(n, path)
setup = "import sys, os; sys.path.insert(0, '../src'); os.chdir('../src')"
nb("notebooks/01_data_preparation.ipynb", [("m", "# 01 Data preparation\nSubsample users, temporal split, survey labels, coverage audit."), ("c", setup),
    ("c", "from data import *\ninter, a, mv, stats = prepare(); save(inter, a, mv, stats); stats"), ("c", "from IPython.display import Image; Image('../figures/fig1_dataset.png')")])
nb("notebooks/02_relevance_training.ipynb", [("m", "# 02 Relevance training (BPR-MF, NeuMF)"), ("c", setup),
    ("c", "!python run_relevance.py"), ("c", "import json; r=json.load(open('../results/relevance_training.json')); {k:(v['val'],v['test']) for k,v in r.items() if isinstance(v,dict)}"),
    ("c", "from IPython.display import Image; Image('../figures/fig2_learning_curves.png')")])
nb("notebooks/03_serendipity_training.ipynb", [("m", "# 03 SerRec head (25 params) + random-frozen control"), ("c", setup),
    ("c", "!python run_serrec.py"), ("c", "!python run_extras.py"), ("c", "from IPython.display import Image; Image('../figures/fig4_transfer_pr.png')")])
nb("notebooks/04_experiments_demo.ipynb", [("m", "# 04 Experiments and Explore Mode demo"), ("c", setup),
    ("c", "!python run_experiments.py\nimport pandas as pd; pd.read_csv('../results/main_table.csv').round(4)"),
    ("c", "from IPython.display import Image, display\nfor f in ['fig3_relevance','fig5_tradeoff','fig6_ablation_distance']: display(Image(f'../figures/{f}.png'))"),
    ("m", "## Interactive demo (cached scores, no inference per slider move)"),
    ("c", """from run_experiments import *
import ipywidgets as W
from IPython.display import display, clear_output
split='test'; demo_users=ctx.users[split][:40]; B=bundle(demo_users, split)
Rn=normalize(B['R'],B['mask']); Sn=normalize(B['S'],B['mask']); Dn=normalize(B['Dn'],B['mask'])
liked=inter[(inter.split=='train')&(inter.rating>=3.5)]
def fav(u):
    gs=pd.Series([g for s in mv.genres.values[liked[liked.u==u].i.values] for g in s.split(',') if g]).value_counts(normalize=True)
    return ', '.join(f'{k} {v:.0%}' for k,v in gs.head(4).items())
user=W.Dropdown(options=[int(u) for u in demo_users], description='user'); lam=W.FloatSlider(value=0.7,min=0,max=1,step=0.1,description='lambda'); out=W.Output()
def show(_=None):
    with out:
        clear_output(); r=list(demo_users).index(user.value); print('Favourite genres:', fav(user.value))
        for nm,f in (('Conventional',Rn[r]),('Explore (R+S+D)',lam.value*Rn[r]+(1-lam.value)*0.5*(Sn[r]+Dn[r]))):
            f=np.where(B['mask'][r],f,-np.inf); top=np.argsort(-f)[:5]; print('\\n'+nm)
            for k,i in enumerate(top,1): print(f' {k}. {mv.title.values[i]} [{mv.genres.values[i]}]  R={Rn[r,i]:.2f} S={Sn[r,i]:.2f} D={Dn[r,i]:.2f}')
user.observe(show,'value'); lam.observe(show,'value'); display(user,lam,out); show()""")])
