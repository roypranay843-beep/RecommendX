"""Build the catalog-only serving assets. Histories stay in the training folder."""

from pathlib import Path

import faiss
import numpy as np
import scipy.sparse as sp


def build(d=Path("data")):
    X = sp.load_npz(d / "x.npz").astype("f")
    pop = np.asarray(X.sum(0)).ravel()
    np.save(d / "pop.npy", pop)
    co = (X.T @ X).tocoo()
    co.data *= co.data / (co.data + 10) / np.sqrt(pop[co.row] * pop[co.col])
    co.setdiag(0)
    co.eliminate_zeros()
    sp.save_npz(d / "cf.npz", co.tocsr())
    V = np.load(d / "v.npy")
    ids = np.flatnonzero(np.linalg.norm(V, axis=1) > 0)
    faiss.omp_set_num_threads(4)
    graph = faiss.IndexHNSWFlat(V.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = 100
    graph.hnsw.efSearch = 100
    index = faiss.IndexIDMap2(graph)
    index.add_with_ids(V[ids], ids)
    faiss.write_index(index, str(d / "hnsw.index"))
    print(index.ntotal, "products indexed")


if __name__ == "__main__":
    build()
