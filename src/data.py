"""Data preparation for Serendipity-2018: subsampling, ID maps, temporal split, labels."""
import numpy as np, pandas as pd
from pathlib import Path
from utils import ROOT, load_config

RAW = ROOT / "data" / "raw" / "serendipity-sac2018"
PROC = ROOT / "data" / "processed"
SER_COLS = ["s_ser_find", "s_ser_imp", "s_ser_rec", "m_ser_find", "m_ser_imp", "m_ser_rec"]
_BOOL = {"TRUE": True, "FALSE": False}

def parse_bool(col):
    """Strict boolean parse: raise on anything but TRUE/FALSE."""
    s = col.astype(str).str.strip().str.upper()
    bad = ~s.isin(_BOOL)
    if bad.any():
        raise ValueError(f"unparseable booleans in {col.name}: {s[bad].unique()[:5]}")
    return s.map(_BOOL).astype(bool)

def load_survey():
    a = pd.read_csv(RAW / "answers.csv", encoding="utf-8-sig")
    for c in SER_COLS:
        a[c] = parse_bool(a[c])
    a["y_ser"] = a[SER_COLS].any(axis=1).astype(int)
    return a

def split_survey_by_user(a, fracs, seed):
    """User-level split, stratified on whether user has any positive; ~fracs of rows."""
    rng = np.random.RandomState(seed)
    g = a.groupby("userId").agg(n=("y_ser", "size"), p=("y_ser", "sum"))
    assign = {}
    for has_pos in (True, False):
        users = g[(g.p > 0) == has_pos].index.values.copy()
        rng.shuffle(users)
        cum = np.cumsum(g.loc[users, "n"].values) / g.loc[users, "n"].sum()
        for u, c in zip(users, cum):
            assign[u] = "train" if c <= fracs[0] else ("val" if c <= fracs[0] + fracs[1] else "test")
    return a.userId.map(assign)

def prepare(cfg=None, extra_users=None):
    cfg = cfg or load_config()
    d = cfg["data"]; seed = cfg["seed"]
    rng = np.random.RandomState(seed)
    tr = pd.read_csv(RAW / "training.csv")
    tr["ts"] = pd.to_datetime(tr.timestamp, unit="ms")
    ans = load_survey()
    ans["survey_split"] = split_survey_by_user(ans, d["survey_split"], seed)
    c1, c2 = pd.Timestamp(d["train_cutoff"]), pd.Timestamp(d["validation_cutoff"])
    tr["split"] = np.where(tr.ts < c1, "train", np.where(tr.ts < c2, "val", "test"))

    # users with >= min_user_ratings training ratings
    ntr = tr[tr.split == "train"].groupby("userId").size()
    ok_users = set(ntr[ntr >= d["min_user_ratings"]].index)
    survey_users = set(ans.userId) & ok_users
    pool = np.array(sorted(ok_users - set(ans.userId)))
    n_extra = extra_users if extra_users is not None else d["additional_users"]
    extra = set(pool) if n_extra < 0 else set(rng.choice(pool, size=min(n_extra, len(pool)), replace=False))   # -1 = all users
    keep_u = survey_users | extra
    tr = tr[tr.userId.isin(keep_u)]

    # items: >= min_item_ratings training ratings, or survey movie with >=1 training rating
    ic = tr[tr.split == "train"].groupby("movieId").size()
    keep_i = set(ic[ic >= d["min_item_ratings"]].index) | (set(ic.index) & set(ans.movieId))
    tr = tr[tr.movieId.isin(keep_i)]

    # id maps (indices only from users/items present in train partition)
    users = np.array(sorted(keep_u)); items = np.array(sorted(keep_i))
    umap = {u: k for k, u in enumerate(users)}; imap = {i: k for k, i in enumerate(items)}
    tr = tr.assign(u=tr.userId.map(umap), i=tr.movieId.map(imap))
    inter = tr[["u", "i", "rating", "timestamp", "split"]].reset_index(drop=True)

    # survey retained pairs
    a = ans[ans.userId.isin(umap) & ans.movieId.isin(imap)].copy()
    a["u"] = a.userId.map(umap); a["i"] = a.movieId.map(imap)

    # movies / genres
    mv = pd.read_csv(RAW / "movies.csv", engine="python", on_bad_lines="skip", usecols=[0, 1, 7], names=["movieId", "title", "genres"], header=0, encoding="utf-8-sig")
    mv = mv[mv.movieId.isin(imap)].copy()
    mv["i"] = mv.movieId.map(imap); mv = mv.sort_values("i")
    mv = mv.set_index("i").reindex(range(len(items)))  # 6 rows may be lost to malformed CSV lines
    mv["movieId"] = items; mv["title"] = mv.title.fillna("?")
    mv["genres"] = mv.genres.fillna("").replace("(no genres listed)", "")
    mv = mv.reset_index().rename(columns={"index": "i"})

    stats = dict(
        n_users=len(users), n_items=len(items), n_interactions=len(inter),
        n_train=int((inter.split == "train").sum()), n_val=int((inter.split == "val").sum()),
        n_test=int((inter.split == "test").sum()),
        survey_pairs_total=len(ans), survey_pairs_kept=len(a),
        survey_coverage=len(a) / len(ans),
        pos_total=int(ans.y_ser.sum()), pos_kept=int(a.y_ser.sum()),
        pos_rate_kept=float(a.y_ser.mean()),
        survey_split_counts=a.survey_split.value_counts().to_dict(),
        survey_split_pos=a.groupby("survey_split").y_ser.sum().to_dict(),
    )
    return inter, a, mv[["i", "movieId", "title", "genres"]], stats

def save(inter, a, mv, stats):
    import json
    PROC.mkdir(parents=True, exist_ok=True)
    inter.to_parquet(PROC / "interactions.parquet"); a.to_parquet(PROC / "survey.parquet")
    mv.to_parquet(PROC / "movies.parquet")
    (PROC / "stats.json").write_text(json.dumps(stats, indent=2, default=str))

def load_processed():
    return (pd.read_parquet(PROC / "interactions.parquet"), pd.read_parquet(PROC / "survey.parquet"),
            pd.read_parquet(PROC / "movies.parquet"))

if __name__ == "__main__":
    inter, a, mv, stats = prepare()
    save(inter, a, mv, stats)
    import json; print(json.dumps(stats, indent=2, default=str))
