import gzip
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer


def split(path):
    raw = pd.read_csv(path, dtype={"user_id": "string", "parent_asin": "string"})
    raw["time"] = pd.to_datetime(
        raw.pop("timestamp"), unit="ms", utc=True, errors="coerce"
    )
    e = (
        raw.dropna()
        .query("1 <= rating <= 5")
        .drop_duplicates()
        .sort_values("time", kind="stable")
    )
    a, b = e.time.quantile([0.8, 0.9], interpolation="lower")
    train = e[e.time < a]
    likes = train[train.rating >= 4].drop_duplicates(["user_id", "parent_asin"])
    users = pd.Index(likes.user_id.unique())
    items = pd.Index(train.parent_asin.unique())
    X = sp.csr_matrix(
        (
            np.ones(len(likes), "f"),
            (users.get_indexer(likes.user_id), items.get_indexer(likes.parent_asin)),
        ),
        shape=(len(users), len(items)),
    )
    assert X.shape == (375440, 90365) and X.nnz == 404489

    def target(s):
        p = s[s.rating >= 4]
        f = p.loc[
            p.time == p.groupby("user_id").time.transform("min"),
            ["user_id", "parent_asin"],
        ].drop_duplicates()
        f = f[~f.user_id.duplicated(keep=False)]
        return np.array(
            [users.get_indexer(f.user_id), items.get_indexer(f.parent_asin)]
        )

    return items, X, target(e[(e.time >= a) & (e.time < b)]), target(e[e.time >= b])


def text(x):
    return " ".join(map(str, x)) if isinstance(x, list) else str(x or "")


if __name__ == "__main__":
    d = Path("data")
    ids, X, val, test = split(d / "All_Beauty.csv.gz")
    print(
        "Train shape", X.shape, "validation and test users", val.shape[1], test.shape[1]
    )
    sp.save_npz(d / "x.npz", X)
    np.savez(d / "targets.npz", validation=val, test=test)
    rows = {}
    with gzip.open(d / "meta.gz") as records:
        for line in records:
            m = json.loads(line)
            rows[m["parent_asin"]] = [
                text(m.get(k))
                for k in ["title", "store", "features", "description", "categories"]
            ]
    frame = pd.DataFrame(
        [rows[i] for i in ids],
        columns=["title", "store", "features", "description", "categories"],
    )
    frame["parent_asin"] = ids
    frame[["parent_asin", "title", "store"]].to_csv(d / "items.csv", index=False)
    docs = []
    for t, s, f, h, c, _ in frame.itertuples(index=False, name=None):
        a = html.unescape(f"{t} {t} {f} {h} {s} {c}".lower())
        docs.append(re.sub("[^a-z0-9]+", " ", re.sub(r"<[^>]+>|https?://\S+", " ", a)))
    T = TfidfVectorizer(
        max_features=50000,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
        sublinear_tf=True,
        dtype=np.float32,
        lowercase=False,
    ).fit_transform(docs)
    sp.save_npz(d / "tf.npz", T)
