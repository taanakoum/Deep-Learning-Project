"""Builds colab/explore_mode_bundle.zip (code only; the dataset is downloaded from GroupLens inside Colab, as its licence
forbids redistribution) and notebooks/colab_full_run.ipynb."""
import zipfile, nbformat as nbf
from pathlib import Path
R = Path(__file__).parent; (R / "colab").mkdir(exist_ok=True)
with zipfile.ZipFile(R / "colab/explore_mode_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in list((R / "src").glob("*.py")) + list((R / "tests").glob("*.py")) + [R / "config.yaml", R / "config_full.yaml"]:
        z.write(p, p.relative_to(R).as_posix())
RAWD = R / "data/raw/serendipity-sac2018"
if not (R / "colab/serendipity_data.zip").exists():   # the user's own downloaded copy, for their own Drive (GroupLens TLS chain fails in Python)
    with zipfile.ZipFile(R / "colab/serendipity_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("training.csv", "answers.csv", "movies.csv", "README.txt"): z.write(RAWD / f, f"serendipity-sac2018/{f}")
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
 md("""# Explore Mode on the full Serendipity-2018 dataset (Colab GPU)
**Part A** reproduces SerRec (Pandey, Kotkov & Semenov, CIKM 2018) as the paper describes it, to check our implementation and give a reference baseline:
- all ~10M ratings as implicit feedback;
- GMF (8 factors) and MLP ([64,32,16,8]) pretrained separately with 4 negatives;
- NeuMF output layer tuned on the serendipity labels with the backbone frozen;
- 5 assumed negatives per user, a 75/25 user split, and NDCG@1-10 against POP / UNPOP / Random / NoTL.

**Part B** trains *our* pipeline on the full dataset (all users with at least 5 training ratings). It keeps the leakage-free global-timeline split and relaxes evaluation to the NCF sampled protocol (1 held-out item vs 100 negatives) for every eligible user, plus full-catalog metrics on fixed 2,000-user samples. It then runs the survey and Explore experiments on that backbone.

**Setup:** Runtime → Change runtime type → GPU. Run the first cell: it mounts Drive and, if `MyDrive/explore_mode/explore_mode_bundle.zip` is not there yet, asks you to pick the zip from your computer (it is then kept on Drive). Everything (checkpoints, results) is written to Drive, so a disconnect loses at most the epoch in progress; rerun the cells to continue."""),
 code("!nvidia-smi -L\nfrom google.colab import drive; drive.mount('/content/drive')\nWORK = '/content/drive/MyDrive/explore_mode'\nimport os; os.makedirs(WORK, exist_ok=True); os.chdir(WORK)\n"
      "if not os.path.exists('explore_mode_bundle.zip'):   # not on Drive yet: pick the zip from your computer\n"
      "    import glob\n"
      "    found = glob.glob('explore_mode_bundle*.zip') + glob.glob('/content/explore_mode_bundle*.zip')\n"
      "    if found: import shutil; shutil.copy(found[0], 'explore_mode_bundle.zip')\n"
      "    else:\n"
      "        from google.colab import files; up = files.upload()   # pick colab/explore_mode_bundle.zip\n"
      "        open('explore_mode_bundle.zip', 'wb').write(next(iter(up.values())))   # saved under the exact name whatever the browser called it\n"
      "print(os.listdir())"),
 code("""assert os.path.exists('explore_mode_bundle.zip'), 'run the first cell and upload colab/explore_mode_bundle.zip'
import urllib.request, zipfile
!unzip -oq explore_mode_bundle.zip -d .
!pip -q install pyarrow pyyaml scikit-learn scipy
for d in ('data/raw', 'data/processed', 'results', 'checkpoints'): os.makedirs(d, exist_ok=True)
if not os.path.exists('data/raw/serendipity-sac2018/training.csv'):
    if os.path.exists('serendipity_data.zip'):   # optional: your own copy on Drive
        zipfile.ZipFile('serendipity_data.zip').extractall('data/raw')
    else:
        # The system CA store lacks GroupLens' emSign root; the current Mozilla bundle (certifi) has it -> full TLS verification kept.
        !pip -q install --upgrade certifi
        import ssl, certifi, shutil
        url = 'https://files.grouplens.org/datasets/serendipity-sac2018/serendipity-sac2018.zip'
        print('downloading ~182 MB ...')
        with urllib.request.urlopen(url, context=ssl.create_default_context(cafile=certifi.where())) as r, open('/content/s.zip', 'wb') as f:
            shutil.copyfileobj(r, f)
        with zipfile.ZipFile('/content/s.zip') as z:
            for f in ('training.csv', 'answers.csv', 'movies.csv', 'README.txt'): z.extract(f'serendipity-sac2018/{f}', 'data/raw')
print(os.listdir('data/raw/serendipity-sac2018'))"""),
 code("!python tests/test_models_metrics.py && python tests/test_phase2.py && python tests/test_train_options.py && python tests/test_day1.py"),
 md("""## Part A: SerRec reproduction
The paper uses batch 254-256 and 20 epochs. On a T4, batch 256 means about 200K steps per epoch (50M pairs with 4 negatives), which takes hours. The default below is batch 1024; the speed estimate prints after 200 steps, so adjust if needed. Set `BATCH=256` for maximum fidelity if your session allows it."""),
 code("EPOCHS, BATCH = 20, 1024\n!cd src && python repro_serrec.py pretrain {EPOCHS} {BATCH} 2>&1 | tee -a ../results/repro_pretrain.log"),
 code("!cd src && python repro_serrec.py evaluate 20 2>&1 | tee ../results/repro_eval.log"),
 code("""import json, pandas as pd
r = json.load(open('results/repro_serrec.json'))
rows = {m: [f"{r['ours'][m][str(k)]['mean']:.3f} ± {r['ours'][m][str(k)]['sd']:.3f}" for k in (1, 3, 5, 10)] + [f"{r['paper'][m][k-1]:.3f}" for k in (1, 3, 5, 10)] for m in r['paper']}
print('pairs', r['n_pairs'], 'positives', r['n_pos'], 'test users with a positive per split', r['n_test_users_with_pos'])
pd.DataFrame(rows, index=[f'ours N@{k}' for k in (1, 3, 5, 10)] + [f'paper N@{k}' for k in (1, 3, 5, 10)]).T"""),
 md("### A2: sensitivity of the reproduction (no re-pretraining, ~10-20 min)\nAssumed negatives drawn from movies the user never rated (the paper does not specify the pool), and the share of the 20 user splits whose N@3 reaches the paper's single-split value."),
 code("""!cd src && python repro_serrec.py evaluate 20 unrated 2>&1 | tail -6
for f_ in ('results/repro_serrec.json', 'results/repro_serrec_unrated.json'):
    try: r = json.load(open(f_)); print(f_, {m: (round(r['ours'][m]['3']['mean'], 3), r.get('share_splits_reaching_paper_n3', {}).get(m)) for m in r['paper']})
    except FileNotFoundError: pass"""),
 md("## Part B: our implementation on the full dataset (laxer but leakage-free protocol)"),
 code("os.environ['EXPLORE_CONFIG'] = f'{WORK}/config_full.yaml'\n!cd src && python run_full.py 2>&1 | grep -v ' {' | tee ../results/full_run.log"),
 code("!cd src && python run_final.py ../checkpoints/neumf_backbone.pt 2>&1 | tail -3"),
 code("""r = json.load(open('results/full_relevance.json')); print('users', r['n_users'], 'items', r['n_items'], 'train ratings', r['n_train'], 'backbone', r.get('backbone'))
rows = {}
for m in ('Popularity', 'RecentPop', 'bpr', 'neumf', 'gmf', 'mlp', 'neumf_pre'):
    if m in r: rows[m] = dict(val_ndcg=r[m]['val']['ndcg'], test_ndcg=r[m]['test']['ndcg'], test_recall=r[m]['test']['recall'], sampled_HR10=r[m]['sampled_test']['hr'], sampled_NDCG10=r[m]['sampled_test']['ndcg'])
pd.DataFrame(rows).T.round(4)"""),
 code("""f = json.load(open('results/final.json'))
for p in ('strict', 'serrec'):
    print(p, 'random N@3', round(f[p]['random']['3'], 3)); print(pd.DataFrame({k: v['ndcg3'] for k, v in f[p]['scorers'].items()}).T[['ndcg', 'vs_random', 'ci']])
print(pd.DataFrame(f['transfer']['serrec']).T)
for p in ('strict', 'serrec'): print(p, 'H1 (R_pct + logpop):', f[p]['h1_logit']['R_pct + logpop'])
print(pd.DataFrame({k: dict(chosen=v['chosen'], test_vs_random=v['test_survey']['vs_random'], ci=v['test_survey']['ci'], base_vs_random=v['test_survey_base']['vs_random'],
      ndcg=v['test_cost']['ndcg'], base_ndcg=v['test_cost_base']['ndcg']) for k, v in f['matched_accuracy'].items()}).T)"""),
 code("!zip -qr results_full.zip results checkpoints/neumf_backbone.pt checkpoints/bpr.pt checkpoints/repro/*.pt\nfrom google.colab import files; files.download('results_full.zip')"),
]
# every cell after the first re-establishes its own state, so cells can be pasted/rerun independently after a runtime restart
PRE = "import os, json, pandas as pd\nWORK = '/content/drive/MyDrive/explore_mode'; os.chdir(WORK)\n"
PRE_B = PRE + "os.environ['EXPLORE_CONFIG'] = f'{WORK}/config_full.yaml'   # full-dataset config for Part B\n"
part_b = False
for c in cells[2:]:
    if c.cell_type == "markdown":
        part_b = part_b or "Part B" in c.source; continue
    c.source = (PRE_B if part_b else PRE) + c.source.replace("os.environ['EXPLORE_CONFIG'] = f'{WORK}/config_full.yaml'\n", "")
n = nbf.v4.new_notebook(); n.cells = cells; n.metadata["accelerator"] = "GPU"; nbf.write(n, R / "notebooks/colab_full_run.ipynb")
print("bundle + notebook written")
