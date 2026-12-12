import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from .data import VIEWS


def weights(prepared, out):
    rows = []
    for v in VIEWS:
        x = np.load(prepared / f"{v}_log.npy")
        s = np.linalg.svd(x, full_matrices=False, compute_uv=False)
        tol = np.finfo(float).eps * max(x.shape) * s[0]
        pos = s[s > tol]
        if not len(pos):
            raise ValueError(f"{v}: no positive singular values")
        rows.append((v, s[0], pos[-1], tol, len(pos), s[0] / pos[-1]))
    table = pd.DataFrame(rows, columns=["view","sigma_max","sigma_min_positive","tolerance","rank","condition"])
    inv = 1 / table.condition
    table["weight"] = 3 * inv / inv.sum()
    table.to_csv(out / "weights.tsv", sep="\t", index=False)


def poisson_block(x, log_input, pcs, seed):
    n = len(x)
    depth = np.count_nonzero(log_input, axis=1) + 1.
    mu = depth[:, None] * (x.sum(0) / depth.sum())
    resid = np.divide(x - mu, np.sqrt(mu), out=np.zeros_like(mu), where=mu > 0)
    np.clip(resid, -np.sqrt(n), np.sqrt(n), out=resid)
    sd = resid.std(0)
    resid -= resid.mean(0)
    resid /= np.where(sd == 0, 1, sd)
    np.clip(resid, -10., 10., out=resid)
    dim = min(pcs, n-1, x.shape[1]-1)
    if dim < 1 or not resid.any():
        raise ValueError("No variation available for graph PCA")
    model = PCA(n_components=dim, svd_solver="full", random_state=seed).fit(resid)
    pc = model.transform(resid)
    return pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-12) / np.sqrt(3)


def centered_edges(z, k):
    if not 2 <= k <= len(z):
        raise ValueError("graph_k must be between 2 and the retained cell count")
    nn = NearestNeighbors(n_neighbors=len(z), algorithm="brute", metric="euclidean").fit(z)
    edges = np.empty((len(z), k), dtype=np.int64)
    for start in range(0, len(z), 128):
        dist, idx = nn.kneighbors(z[start:start+128])
        for j, (d, ix) in enumerate(zip(dist, idx)):
            i = start + j
            ordered = ix[np.lexsort((ix, d))]
            edges[i] = np.r_[i, ordered[ordered != i][:k-1]]
    return edges


def graph(prepared, cfg, out):
    blocks = [poisson_block(sparse.load_npz(prepared / f"{v}_counts.npz").toarray(),
                            np.load(prepared / f"{v}_log.npy"), cfg["graph_pcs"], cfg["graph_seed"])
              for v in VIEWS]
    edges = centered_edges(np.concatenate(blocks, axis=1), cfg["graph_k"])
    np.save(out / "centered_edges.npy", edges)
