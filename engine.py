"""Candidate generation and ranking shared by offline evaluation and the API."""

from pathlib import Path

import faiss
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.preprocessing import normalize

SOURCES = ("Content", "CF", "Popularity", "Single", "Max", "RoundRobin")
WEIGHTS = np.array([0.2, 0.3, 0.3, 0, 0, 0.2])


def combine(lists):
    items = np.array(sorted(set().union(*lists)), dtype=np.int32)
    ranks = np.zeros((len(items), len(SOURCES)), np.float32)
    for j, ids in enumerate(lists):
        if len(ids):
            ranks[np.searchsorted(items, ids), j] = np.arange(1, len(ids) + 1)
    return items, ranks


def hybrid(ranks):
    return np.where(ranks > 0, 1 / (30 + ranks), 0).astype(float) @ WEIGHTS


def features(r, pop, z, h, n_history, n_interests):
    """Zero denotes absence in a source. Keep feature order identical to the saved booster."""
    f = {}
    for name, a in zip(SOURCES, r.T):
        f[name + "_Rank"] = np.where(a > 0, a, 101)
        f[name + "_Reciprocal_Rank"] = np.where(a > 0, 1 / (10 + a), 0)
        f[name + "_Present"] = a > 0
        f[name + "_Top10"] = (a > 0) & (a <= 10)
    count = (r > 0).sum(1)
    f["Source_Count"] = count
    f["Best_Rank"] = np.where(r > 0, r, 101).min(1)
    f["Average_Rank"] = r.sum(1) / np.maximum(count, 1)
    for k in (10, 20):
        f[f"Top_{k}_Source_Count"] = ((r > 0) & (r <= k)).sum(1)
    f["Semantic_Source_Count"] = (r[:, 3:] > 0).sum(1)
    for k in (5, 10, 30, 60):
        f[f"RRF_{k}"] = np.where(r > 0, 1 / (k + r), 0).sum(1)
    f["Product_Popularity"] = pop
    f["Log_Popularity"] = np.log1p(pop)
    f["History_Length"] = np.full(len(r), n_history)
    f["Interest_Count"] = np.full(len(r), n_interests)
    f["Interest_Ratio"] = np.full(len(r), n_interests / max(1, n_history))
    sim = z @ h.T if len(h) else np.zeros((len(r), 1))
    for key, fn in [
        ("Max", np.max),
        ("Mean", np.mean),
        ("Min", np.min),
        ("Std", np.std),
    ]:
        f[key + "_History_Similarity"] = fn(sim, axis=1)
    profile = h.mean(0) if len(h) else np.zeros(z.shape[1])
    f["User_Profile_Similarity"] = z @ (profile / max(np.linalg.norm(profile), 1e-12))
    return np.column_stack(list(f.values())).astype("f"), list(f)


def profiles(z):
    if len(z) < 2:
        return z
    labels = fcluster(
        linkage(z, method="average", metric="cosine"), 0.45, criterion="distance"
    )
    groups = sorted(np.unique(labels), key=lambda g: -(labels == g).sum())
    return normalize(np.vstack([z[labels == g].mean(0) for g in groups]))


def top_positive(s):
    ids = np.flatnonzero(s > 0)
    if len(ids) > 100:
        cutoff = np.partition(s[ids], -100)[-100]
        ids = ids[s[ids] >= cutoff]
    return ids[np.lexsort((ids, -s[ids]))[:100]]


class Engine:
    def __init__(self, d="data", load_ranker=True):
        d = Path(d)
        self.items = pd.read_csv(d / "items.csv", keep_default_na=False)
        self.ids = pd.Index(self.items.parent_asin)
        self.T = sp.load_npz(d / "tf.npz").tocsr().astype("f")
        self.B = self.T.T.tocsr()
        self.C = sp.load_npz(d / "cf.npz").tocsr().astype("f")
        self.V = np.load(d / "v.npy").astype("f")
        self.valid = np.linalg.norm(self.V, axis=1) > 0
        self.pop = np.load(d / "pop.npy")
        self.order = np.lexsort((self.ids.to_numpy(), -self.pop))
        self.index = faiss.read_index(str(d / "hnsw.index"))
        self.wrapped = hasattr(self.index, "id_map")
        graph = faiss.downcast_index(self.index.index) if self.wrapped else self.index
        graph.hnsw.efSearch = 100
        self.mapping = (
            faiss.vector_to_array(self.index.id_map)
            if self.wrapped
            else np.load(d / "ids.npy")
        )
        n = len(self.ids)
        assert self.ids.is_unique and n == len(self.V) == self.T.shape[0] == len(
            self.pop
        )
        assert self.C.shape == (n, n) and self.V.shape[1] == self.index.d
        assert np.array_equal(np.sort(self.mapping), np.flatnonzero(self.valid))
        self.model = (
            lgb.Booster(model_file=str(d / "ranker.txt")) if load_ranker else None
        )

    def search(self, queries, seen, k=100):
        faiss.omp_set_num_threads(1)
        _, idx = self.index.search(
            np.ascontiguousarray(queries, dtype="f"),
            min(k + len(seen) + 10, self.index.ntotal),
        )
        for row in idx:
            row = row[row >= 0]
            if not self.wrapped:
                row = self.mapping[row]
            yield [int(i) for i in row if i not in seen][:k]

    def lexical(self, X):
        content = (normalize(X @ self.T) @ self.B).toarray()
        for s, c in zip(content, (X @ self.C).toarray()):
            yield top_positive(s), top_positive(c)

    def candidates(self, h, lex=None):
        h = np.unique(np.asarray(h, dtype=int))
        seen = set(h)
        if lex is None:
            row = sp.csr_matrix(
                (np.ones(len(h), "f"), (np.zeros(len(h), int), h)),
                shape=(1, len(self.ids)),
            )
            lex = next(self.lexical(row))
        t, c = ([i for i in a if i not in seen] for a in lex)
        p = [i for i in self.order[: 100 + len(h)] if i not in seen][:100]
        z = self.V[h[self.valid[h]]]
        q = profiles(z)
        one = mx = rr = p
        if len(q):
            one = next(self.search(normalize(z.mean(0, keepdims=True)), seen))
            mx = rr = one
            if len(q) > 1:
                from itertools import zip_longest

                branches = list(self.search(q, seen))
                rr = list(
                    dict.fromkeys(
                        i
                        for row in zip_longest(*branches)
                        for i in row
                        if i is not None
                    )
                )
                pool = list(dict.fromkeys(i for b in branches for i in b))
                if pool:
                    best = (self.V[pool] @ q.T).max(1)
                    mx = np.array(pool)[np.argsort(-best, kind="stable")[:100]]

        def fill(a):
            return list(dict.fromkeys([*a, *p]))[:100]

        items, r = combine([t, c, p, fill(one), fill(mx), fill(rr)])
        x, names = features(r, self.pop[items], self.V[items], z, len(h), len(q))
        return items, r, x, names

    def recommend(self, h, k=10):
        if not len(h):
            return [(i, "Popularity") for i in self.order[:k]]
        items, r, x, names = self.candidates(h)
        if self.model.feature_name() != names:
            raise ValueError("Feature schema mismatch")
        score = self.model.predict(x, num_threads=1)
        return [
            (items[j], ", ".join(s for s, a in zip(SOURCES, r[j]) if a))
            for j in np.lexsort((items, -score))[:k]
        ]
