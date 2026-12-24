"""Shared analysis core used by the CLI, the Gradio app and the Streamlit app.

Everything here works on cached outputs (metadata.csv + features/*.npy);
nothing re-extracts features.

Similarity method: each feature matrix is standardised per dimension
(z-score over the whole dataset), then L2-normalised per row, so the dot
product of two rows is their cosine similarity.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent  # project root
DATA_DIR = ROOT / "data"
FEATURES_DIR = ROOT / "features"
METADATA_CSV = ROOT / "metadata.csv"

# Biological order of the cell cycle; used for sorting and colour legends.
PHASES = ["G1", "S", "G2", "Prophase", "Metaphase", "Anaphase", "Telophase"]
PHASE_COLOURS = {
    "G1": (66, 133, 244),
    "S": (52, 168, 83),
    "G2": (251, 188, 5),
    "Prophase": (234, 67, 53),
    "Metaphase": (171, 71, 188),
    "Anaphase": (0, 172, 193),
    "Telophase": (255, 112, 67),
}
# Brightfield + darkfield only: the honest default, since phase labels came from DNA content.
DEFAULT_FEATURE = "cnn_labelfree"
ORDERINGS = ["raster", "random", "similarity_pca", "similarity_to_query"]


def load_metadata(path=METADATA_CSV):
    return pd.read_csv(path)


def available_features(features_dir=FEATURES_DIR):
    """Cached feature names, DEFAULT_FEATURE first if present."""
    names = sorted(p.stem for p in Path(features_dir).glob("*.npy"))
    return sorted(names, key=lambda n: n != DEFAULT_FEATURE)


def normalise(X):
    """Z-score each column, then L2-normalise each row (cosine-ready)."""
    X = np.asarray(X, dtype=np.float32)
    X = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-6)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def load_features(name, features_dir=FEATURES_DIR):
    return normalise(np.load(Path(features_dir) / f"{name}.npy"))


def cosine_to(X, query):
    """Cosine similarity of every row of normalised X to row `query`."""
    return X @ X[query]


def top_k(X, query, k=12, candidates=None):
    """Indices and similarities of the k most similar rows to `query` (excluding itself).

    `candidates` optionally restricts the search to a subset of row indices.
    """
    pool = np.arange(len(X)) if candidates is None else np.asarray(candidates)
    pool = pool[pool != query]
    sims = X[pool] @ X[query]
    k = min(k, len(pool))
    best = np.argpartition(-sims, k - 1)[:k]
    best = best[np.argsort(-sims[best])]
    return pool[best], sims[best]


def sample_items(labels, n, seed=0, stratified=True):
    """Pick n row indices; stratified gives each phase an equal share where possible.

    Rare phases (mitosis) would otherwise vanish from a random sample of the
    G1/S/G2-dominated dataset.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    n = min(n, len(labels))
    if not stratified:
        return np.sort(rng.choice(len(labels), n, replace=False))
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    picked, remaining = [], n
    # Smallest classes first so their leftover quota flows to the larger ones.
    for i, g in enumerate(sorted(groups, key=len)):
        take = min(len(g), remaining // (len(groups) - i))
        picked.append(rng.choice(g, take, replace=False))
        remaining -= take
    return np.sort(np.concatenate(picked))


def order_items(items, method, X=None, n_cols=20, seed=0, query=None):
    """Return `items` (row indices) rearranged by one of ORDERINGS.

    raster              - dataset order (item_id)
    random              - seeded shuffle
    similarity_pca      - 2-D layout: sort by 1st principal component into
                          rows, then sort each row by the 2nd component, so
                          neighbouring tiles are similar in both directions
    similarity_to_query - most similar to `query` first (query placed first)
    """
    items = np.asarray(items)
    if method == "raster":
        return np.sort(items)
    if method == "random":
        return np.random.default_rng(seed).permutation(items)
    if method == "similarity_pca":
        Z = X[items] - X[items].mean(axis=0)
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        pc = Z @ vt[:2].T
        by_pc1 = items[np.argsort(pc[:, 0], kind="stable")]
        pc2 = dict(zip(items, pc[:, 1]))
        rows = [by_pc1[i:i + n_cols] for i in range(0, len(by_pc1), n_cols)]
        return np.concatenate([r[np.argsort([pc2[j] for j in r], kind="stable")] for r in rows])
    if method == "similarity_to_query":
        if query is None:
            raise ValueError("similarity_to_query needs a query item")
        rest = items[items != query]
        rest = rest[np.argsort(-(X[rest] @ X[query]), kind="stable")]
        return np.concatenate([[query], rest])
    raise ValueError(f"unknown ordering {method!r}; choose from {ORDERINGS}")


def precision_at_k(X, labels, k=10, chunk=2048):
    """Per-phase mean fraction of each item's k nearest neighbours sharing its phase.

    Returns a DataFrame with the chance level (class prior) alongside, since a
    raw precision means little when classes are this imbalanced.
    """
    labels = np.asarray(labels)
    hits = np.empty(len(X), dtype=np.float32)
    for start in range(0, len(X), chunk):
        sims = X[start:start + chunk] @ X.T
        rows = np.arange(sims.shape[0])
        sims[rows, rows + start] = -np.inf  # exclude self
        nn = np.argpartition(-sims, k, axis=1)[:, :k]
        hits[start:start + chunk] = (labels[nn] == labels[start:start + chunk, None]).mean(axis=1)
    df = pd.DataFrame({"phase": labels, "precision": hits})
    out = df.groupby("phase").agg(n=("precision", "size"), precision_at_k=("precision", "mean"))
    out["chance"] = out["n"] / len(labels)
    order = [p for p in PHASES if p in out.index] + [p for p in out.index if p not in PHASES]
    return out.loc[order]
