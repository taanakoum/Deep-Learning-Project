import numpy as np

def ndcg_at_k_binary(ranked_rel, n_rel_total, k):
    """ranked_rel: [k] 0/1 relevance in ranked order; n_rel_total: number of relevant items overall."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (ranked_rel[:k] * disc[:len(ranked_rel[:k])]).sum()
    idcg = disc[:min(n_rel_total, k)].sum()
    return dcg / idcg if idcg > 0 else 0.0

def relevance_metrics(scores, mask, targets, k=10):
    """scores [U,M] (higher better); mask [U,M] bool True=eligible; targets: list of arrays of liked item ids.
    Returns mean NDCG@k, Recall@k, HR@k over users with >=1 eligible target; plus top-k lists."""
    s = np.where(mask, scores, -np.inf)
    top = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.take_along_axis(s, top, 1).argsort(1)[:, ::-1]
    top = np.take_along_axis(top, order, 1)
    nd, rc, hr, n = 0.0, 0.0, 0.0, 0
    for u in range(len(targets)):
        t = np.intersect1d(targets[u], np.where(mask[u])[0])
        if len(t) == 0:
            continue
        rel = np.isin(top[u], t).astype(float)
        nd += ndcg_at_k_binary(rel, len(t), k); rc += rel.sum() / len(t); hr += float(rel.sum() > 0); n += 1
    n = max(n, 1)
    return dict(ndcg=nd / n, recall=rc / n, hr=hr / n, n_users=n), top

def survey_ndcg(users, scores, labels, k=3):
    """Per surveyed user, rank judged movies by score; NDCG@k over users with >=1 positive."""
    users, scores, labels = map(np.asarray, (users, scores, labels))
    vals = []
    for u in np.unique(users):
        m = users == u
        y = labels[m]
        if y.sum() == 0:
            continue
        order = np.argsort(-scores[m], kind="stable")
        vals.append(ndcg_at_k_binary(y[order][:k].astype(float), int(y.sum()), k))
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)

def ild(top, genre_unit):
    """Mean intra-list genre cosine distance. top [U,k] item ids; genre_unit [M,G] L2-normalised rows."""
    out = []
    for row in top:
        g = genre_unit[row]
        cos = g @ g.T
        iu = np.triu_indices(len(row), 1)
        out.append((1 - cos[iu]).mean())
    return float(np.mean(out))

def novelty(top, counts):
    p = (counts + 1) / (counts.sum() + len(counts))
    return float((-np.log2(p[top])).mean())
