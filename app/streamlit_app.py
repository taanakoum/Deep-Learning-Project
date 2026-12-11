"""Explore Mode demo.  Run from the repo root:  streamlit run app/streamlit_app.py
Scores come from the trained NeuMF-pre backbone, the frozen SerRec head and the unexpectedness modules, computed ONCE
(src/demo.py, cached to checkpoints/demo_cache_*.pkl). The sliders only re-weight cached scores: no model call per move."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, streamlit as st
import demo   # set EXPLORE_CONFIG=config_full.yaml to show the full-data (Ruche) model from checkpoints/demo_cache_config_full_40.pkl

st.set_page_config(page_title="Explore Mode", layout="wide")

@st.cache_resource(show_spinner="Scoring the catalogue once (first run only, ~1-2 min)...")
def load(): return demo.build(str(ROOT / "checkpoints/neumf_backbone.pt"))
D = load()

st.title("Explore Mode: from what you like to what might surprise you")
st.caption("score = λ · relevance + (1 − λ) · [ η · serendipity + (1 − η) · unexpectedness ]   ·   all scores min-max normalised per user")

with st.sidebar:
    st.header("Controls")
    labels = {int(u): f"user {int(u)}  ({demo.favourite_genres(D, int(u), 2)})" for u in D["users"]}
    user = st.selectbox("User", list(labels), format_func=labels.get)
    lam = st.slider("λ: relevance weight (1 = conventional)", 0.0, 1.0, 0.9, 0.05)
    eta = st.slider("η: serendipity head vs unexpectedness", 0.0, 1.0, 0.5, 0.05,
                    help="1 = only the SerRec serendipity head; 0 = only distance from your history")
    dname = st.selectbox("Unexpectedness measure", list(demo.D_TERMS))
    unpop = st.slider("Unpopularity boost (SOG-style)", 0.0, 1.0, 0.0, 0.05)
    k = st.slider("List length", 5, 20, 10)

r = list(map(int, D["users"])).index(user)
st.markdown(f"**Taste profile:** {demo.favourite_genres(D, user, 5)}")
recent = D["hist"].get(user, [])[:6]
st.markdown("**Recently liked:** " + " · ".join(D["mv"].title.values[recent]))

conv, ctop = demo.top_k(D, r, 1.0, k=k)
expl, etop = demo.top_k(D, r, lam, eta, demo.D_TERMS[dname], unpop, k=k)
prof = demo.genre_profile(D, user)
def stats(top):
    gs = [g for i in top for g in D["mv"].genres.values[i].split(",") if g]
    return dict(median_likes=int(np.median(D["cnt"][top])), genres=len(set(gs)), new_genre=np.mean([any(prof.get(g, 0) < 0.02 for g in D["mv"].genres.values[i].split(",") if g) for i in top]))
sc, se = stats(ctop), stats(etop)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Overlap with conventional", f"{len(set(ctop) & set(etop))}/{k}")
c2.metric("Median popularity (likes)", se["median_likes"], se["median_likes"] - sc["median_likes"], delta_color="inverse")
c3.metric("Distinct genres", se["genres"], se["genres"] - sc["genres"])
c4.metric("Items with a genre new to you", f"{se['new_genre']:.0%}", f"{(se['new_genre'] - sc['new_genre']) * 100:+.0f} pp")

fmt = {"relevance": "{:.2f}", "serendipity": "{:.2f}", "unexpectedness": "{:.2f}"}
left, right = st.columns(2)
with left:
    st.subheader("Conventional (λ = 1)")
    st.dataframe(conv.style.format(fmt), width="stretch")
with right:
    st.subheader(f"Explore (λ = {lam:.2f}, η = {eta:.2f})")
    new = ~expl.title.isin(conv.title)
    st.dataframe(expl.style.format(fmt).apply(lambda row: ["background-color: #e8f4ea" if new[row.name] else "" for _ in row], axis=1), width="stretch")
    st.caption("Green rows are not in the conventional list.")

with st.expander("What our offline evaluation found (read before trusting the slider)"):
    st.markdown("""
- **Relevance:** NeuMF-pre (the backbone here) beats BPR-MF on a leakage-free temporal split: test NDCG@10 0.116 vs 0.106 over 3 seeds.
- **Exploration works as a control.** Lowering λ raises catalogue coverage, long-tail share and genre diversity at a measured accuracy cost.
- **But surveyed serendipity does not improve.** Serendipity-2018's judged movies are each user's *least popular* liked films. Both the SerRec head and the unexpectedness scores mostly pick up popularity:
  - ranking unpopular movies first does as well as SerRec, including in our reproduction of the paper;
  - unexpectedness computed from a *random other user's* history scores the same as from the user's own history.
- Read the "serendipity" column as "looks like the kind of movie people called serendipitous", not as a personal guarantee.""")
    figs = ROOT / "results/figures"
    for f in ("tradeoff.png", "beyond_accuracy.png"):
        if (figs / f).exists(): st.image(str(figs / f))
