"""Step 2. Every space the SNCP is fitted in: the weighted feature space and its non-linear reductions.

Alternative A (genres as weighted coordinates): the 26-D weighted space of features.py, and its reductions
  umap, autoencoder, isomap, diffusion (diffusion maps), kpca (kernel PCA, RBF) to 3, 5 and 8 dimensions.
Alternative B (Gaussian on the continuous features x Bernoulli on the genres): the Gaussian part is the 6-D
  weighted continuous space, or its reductions to 3 and 5 dimensions (8 > 6 is not a reduction); the 20 genre
  indicators are kept apart, unchanged.
Every space is judged with the neighbour metric (pop, genre) on the held-out films, as in features.py.

    python -m experiments.sncp_features.reduce
Writes results/sncp_features/spaces/<A|B>_<method>_<d>.npz (x: (J, d), B also G) and spaces.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import KernelPCA
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestNeighbors

from experiments.sncp_features.features import (
    CLEAN,
    CONT,
    OUT,
    training_counts,
    weighted,
)
from scripts.weight_search import Scorer, genre_sets

SPACES = OUT / "spaces"
METHODS = ["umap", "autoencoder", "isomap", "diffusion", "kpca"]
SEED = 42


def umap_(Z, d):
    import umap

    return umap.UMAP(
        n_components=d, n_neighbors=30, min_dist=0.1, random_state=SEED
    ).fit_transform(Z)


def autoencoder(Z, d, epochs=300):
    """MLP autoencoder (in -> 64 -> 32 -> d -> 32 -> 64 -> in), MSE, Adam, early stop on 10% validation."""
    torch.manual_seed(SEED)
    X = torch.tensor(Z, dtype=torch.float32)
    perm = torch.randperm(len(X))
    val, tr = X[perm[: len(X) // 10]], X[perm[len(X) // 10 :]]
    D = X.shape[1]
    enc = torch.nn.Sequential(
        torch.nn.Linear(D, 64),
        torch.nn.ELU(),
        torch.nn.Linear(64, 32),
        torch.nn.ELU(),
        torch.nn.Linear(32, d),
    )
    dec = torch.nn.Sequential(
        torch.nn.Linear(d, 32),
        torch.nn.ELU(),
        torch.nn.Linear(32, 64),
        torch.nn.ELU(),
        torch.nn.Linear(64, D),
    )
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    best, best_state, wait = np.inf, None, 0
    for ep in range(epochs):
        for idx in torch.randperm(len(tr)).split(128):
            opt.zero_grad()
            loss = ((dec(enc(tr[idx])) - tr[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = ((dec(enc(val)) - val) ** 2).mean().item()
        if v < best - 1e-5:
            best, wait, best_state = v, 0, [p.clone() for p in enc.parameters()]
        else:
            wait += 1
            if wait > 20:
                break
    for p, s in zip(enc.parameters(), best_state):
        p.data = s
    with torch.no_grad():
        return enc(X).numpy()


def isomap(Z, d):
    return Isomap(n_neighbors=15, n_components=d).fit_transform(Z)


def diffusion(Z, d, k=15, t=1):
    """Diffusion maps: kNN Gaussian affinities (local bandwidth), alpha = 1 normalisation, top eigenvectors."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    dist, ind = nn.kneighbors(Z)
    eps = dist[:, -1]
    rows = np.repeat(np.arange(len(Z)), k + 1)
    w = np.exp(-dist.ravel() ** 2 / (eps[rows] * eps[ind.ravel()]))
    from scipy.sparse import csr_matrix

    W = csr_matrix((w, (rows, ind.ravel())), shape=(len(Z), len(Z)))
    W = (W + W.T) / 2
    q = np.asarray(W.sum(1)).ravel()
    W = csr_matrix(
        W.multiply(1 / q[:, None]).multiply(1 / q[None, :])
    )  # alpha = 1: remove density
    s = np.asarray(W.sum(1)).ravel()
    S = W.multiply(1 / np.sqrt(s)[:, None]).multiply(
        1 / np.sqrt(s)[None, :]
    )  # symmetric conjugate of P
    vals, vecs = eigsh(S.tocsc(), k=d + 1, which="LA")
    order = np.argsort(-vals)
    vals, vecs = (
        vals[order],
        vecs[:, order] / np.sqrt(s)[:, None],
    )  # right eigenvectors of P
    return vecs[:, 1:] * vals[1:] ** t


def kpca(Z, d):
    """RBF kernel PCA, fitted on 3000 films, then every film transformed; gamma = 1 / median squared distance."""
    rng = np.random.default_rng(SEED)
    sub = Z[rng.choice(len(Z), 3000, replace=False)]
    sq = ((sub[:500, None] - sub[None, :500]) ** 2).sum(-1)
    kp = KernelPCA(
        n_components=d, kernel="rbf", gamma=1 / np.median(sq[sq > 0]), random_state=SEED
    ).fit(sub)
    return kp.transform(Z)


REDUCE = {
    "umap": umap_,
    "autoencoder": autoencoder,
    "isomap": isomap,
    "diffusion": diffusion,
    "kpca": kpca,
}


def main():
    SPACES.mkdir(parents=True, exist_ok=True)
    z = np.load(OUT / "features.npz", allow_pickle=True)
    lam = json.loads((OUT / "weights.json").read_text())
    clean = pd.read_csv(CLEAN)
    X, G = z["X"], z["G"]
    ZA = weighted(X, G, lam)
    ZB = ZA[:, : len(CONT)]
    blocks = {"all": ZA}
    scorer = Scorer(blocks, ["all"], clean, training_counts(clean), genre_sets(clean))
    rows = []
    jobs = [("A", "full", ZA.shape[1], None), ("B", "full", ZB.shape[1], None)]
    jobs += [("A", m, d, m) for m in METHODS for d in (3, 5, 8)]
    jobs += [("B", m, d, m) for m in METHODS for d in (3, 5)]
    for alt, name, d, method in jobs:
        src = ZA if alt == "A" else ZB
        x = src if method is None else REDUCE[method](src.astype(np.float64), d)
        x = np.asarray(x, np.float64)
        # neighbour metric: for B the genres enter as well (the kernel uses both parts)
        judged = (
            x if alt == "A" else np.concatenate([x / x.std() * ZB.std(), G], axis=1)
        )
        pop, genre = scorer.evaluate_space(judged, held_out=True)
        tag = f"{alt}_{name}_{d}"
        out = dict(x=x, movieId=z["movieId"]) | (dict(G=G) if alt == "B" else {})
        np.savez_compressed(SPACES / f"{tag}.npz", **out)
        rows.append(
            dict(
                space=tag,
                alt=alt,
                method=name,
                d=d,
                heldout_pop=pop,
                heldout_genre=genre,
            )
        )
        print(f"{tag:22s} held-out pop {pop:.4f} genre {genre:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "spaces.csv", index=False)


if __name__ == "__main__":
    main()
