"""Fit on validation queries and score the final period once per run."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from engine import Engine, hybrid


def ranker():
    return lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=80,
        learning_rate=0.04,
        num_leaves=7,
        max_depth=3,
        min_child_samples=100,
        reg_alpha=0.5,
        reg_lambda=5,
        colsample_bytree=0.85,
        lambdarank_truncation_level=15,
        random_state=42,
        n_jobs=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def fit(rows, indices, names):
    groups = [rows[i] for i in indices if rows[i][1].any()]
    if not groups:
        raise ValueError("No retrieved targets in training groups")
    return (
        ranker()
        .fit(
            np.vstack([x for x, y in groups]),
            np.concatenate([y for x, y in groups]),
            group=[len(y) for x, y in groups],
            feature_name=names,
        )
        .booster_
    )


def position(items, target):
    hits = np.flatnonzero(items[:100] == target)
    return int(hits[0] + 1) if len(hits) else 101


def evaluate(e, X, targets, stage):
    u, y = targets
    warm = np.flatnonzero(u >= 0)
    lookup = np.full(len(e.ids) + 1, 101)
    lookup[e.order[:100]] = np.arange(1, 101)
    ranks = {m: lookup[y].copy() for m in ["Popularity", "Hybrid", "LambdaRank"]}
    rows = []
    candidates = []
    for a in range(0, len(warm), 64):
        idx = warm[a : a + 64]
        for i, lex in zip(idx, e.lexical(X[u[idx]])):
            items, r, x, names = e.candidates(X[u[i]].indices, lex)
            assert np.isfinite(x).all() and len(names) == 44
            ranks["Popularity"][i] = position(
                items[np.argsort(np.where(r[:, 2] > 0, r[:, 2], 999))], y[i]
            )
            score = hybrid(r)
            ranks["Hybrid"][i] = position(items[np.lexsort((items, -score))], y[i])
            rows.append((x, (items == y[i]).astype(int)))
            candidates.append(items)
    retrieved = np.array([bool(labels.any()) for _, labels in rows])
    print(
        stage,
        len(warm),
        "warm users,",
        retrieved.sum(),
        "retrieved targets",
        flush=True,
    )

    def predict(model, indices):
        assert model.feature_name() == names
        scores = model.predict(np.vstack([rows[j][0] for j in indices]), num_threads=2)
        offset = 0
        for j in indices:
            items = candidates[j]
            s = scores[offset : offset + len(items)]
            offset += len(items)
            ranks["LambdaRank"][warm[j]] = position(
                items[np.lexsort((items, -s))], y[warm[j]]
            )

    if stage == "validation":
        for train, valid in StratifiedKFold(5, shuffle=True, random_state=42).split(
            warm, retrieved
        ):
            predict(fit(rows, train, names), valid)
        e.model = fit(rows, range(len(rows)), names)
        e.model.save_model("data/ranker.txt")
    else:
        predict(e.model, range(len(rows)))
    records = []
    for group, mask in [
        ("overall", u >= -1),
        ("warm", u >= 0),
        ("cold", u < 0),
        ("warm_known", (u >= 0) & (y >= 0)),
    ]:
        for m, r in ranks.items():
            b = r[mask]
            records.append(
                {
                    "split": stage,
                    "group": group,
                    "model": m,
                    "users": len(b),
                    "hits10": (b <= 10).sum(),
                    "recall10": (b <= 10).mean(),
                    "recall100": (b <= 100).mean(),
                    "ndcg10": np.mean((b <= 10) / np.log2(1 + b)),
                }
            )
    if stage == "test":
        a, b = [ranks[m][warm] for m in ["Hybrid", "LambdaRank"]]
        delta = (b <= 10) / np.log2(1 + b) - (a <= 10) / np.log2(1 + a)
        rng = np.random.default_rng(42)
        boot = np.concatenate(
            [rng.choice(delta, (100, len(delta))).mean(1) for _ in range(50)]
        )
        print(
            "Warm NDCG difference, 95% paired interval",
            delta.mean(),
            np.quantile(boot, [0.025, 0.975]),
        )
    return records


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        e = Engine(load_ranker=False)
        X = sp.load_npz("data/x.npz").tocsr().astype("f")
        with np.load("data/targets.npz") as splits:
            records = evaluate(e, X, splits["validation"], "validation")
            records += evaluate(e, X, splits["test"], "test")
        report = pd.DataFrame(records)
        Path("runs").mkdir(exist_ok=True)
        report.to_csv("runs/metrics.csv", index=False)
        print(report.to_string(index=False))
