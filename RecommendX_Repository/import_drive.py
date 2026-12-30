"""Convert existing RecommendX checkpoints into the minimal API directory."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from engine import Engine


def convert(root, d):
    def locate(name):
        matches = list(root.rglob(name))
        if not matches:
            raise FileNotFoundError(name)
        return max(matches, key=lambda p: p.stat().st_mtime)

    d.mkdir(parents=True, exist_ok=False)
    meta = pd.read_csv(
        locate("RecommendX_Semantic_Item_Mapping.csv"), keep_default_na=False
    ).sort_values("item_idx")
    assert len(meta) == 90365 and np.array_equal(meta.item_idx, np.arange(len(meta)))
    for filename in ["RecommendX_TFIDF_Item_Mapping.csv", "item_mapping.csv"]:
        mapping = pd.read_csv(locate(filename), keep_default_na=False).sort_values(
            "item_idx"
        )
        assert np.array_equal(mapping.parent_asin, meta.parent_asin), filename
    meta[["parent_asin", "title", "store"]].to_csv(d / "items.csv", index=False)
    X = sp.load_npz(locate("user_item_matrix.npz"))
    assert X.shape == (375440, len(meta)) and X.nnz == 404489
    np.save(d / "pop.npy", np.asarray(X.sum(0)).ravel())
    for name, target in {
        "adjusted_similarity.npz": "cf.npz",
        "RecommendX_Semantic_Embeddings.npy": "v.npy",
        "RecommendX_TFIDF_Matrix.npz": "tf.npz",
        "RecommendX_HNSW.index": "hnsw.index",
        "RecommendX_FAISS_Product_IDs.npy": "ids.npy",
        "RecommendX_Final_LambdaRank.txt": "ranker.txt",
    }.items():
        shutil.copyfile(locate(name), d / target)
    e = Engine(d)
    settings = json.loads(locate("RecommendX_Final_Config.json").read_text())
    assert e.model.feature_name() == settings["ranking_features"]
    assert e.model.num_trees() == 80 and e.model.num_feature() == 44
    assert np.array_equal(e.mapping, np.load(d / "ids.npy"))
    print("Loaded", e.index.ntotal, "indexed products")
    print(
        "Top 10 for the sample history:",
        [e.ids[i] for i, _ in e.recommend(X.tocsr()[125].indices)],
    )


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path("data"))
