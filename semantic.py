"""Normalize three fused512 blocks and fit PCA using original Train endpoints."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def row_l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def semantic_features(path, names, train_pairs, dimension=128, seed=0):
    frame = pd.read_csv(path)
    ids = frame.gene_name.astype(str).str.strip().str.upper()
    if frame.gene_name.isna().any() or ids.duplicated().any() or ids.eq("").any():
        raise ValueError("Empty or duplicated fused gene identity")
    raw = frame[[f"dim_{i}" for i in range(1536)]].to_numpy(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite fused values")
    valid = (np.linalg.norm(raw.reshape(len(raw), 3, 512), axis=2) >= 1e-8).all(axis=1)
    lookup = {name: i for i, name in enumerate(ids)}
    rows = np.array([lookup.get(name.strip().upper(), -1) for name in names])
    available = rows >= 0
    available[available] &= valid[rows[available]]
    covered = np.flatnonzero(available)
    fit_ids = np.intersect1d(covered, np.unique(train_pairs))
    if len(fit_ids) < 2:
        raise ValueError("PCA needs at least two covered Train endpoints")
    fitting, values = raw[rows[fit_ids]].astype(np.float64), raw[rows[covered]].astype(np.float64)
    blocks = []
    for start in (0, 512, 1024):
        block = fitting[:, start:start + 512]
        mean, std = block.mean(0), np.maximum(block.std(0), 1e-6)
        blocks.append(row_l2((values[:, start:start + 512] - mean) / std))
    normalized = row_l2(np.concatenate(blocks, axis=1)).astype(np.float32)
    dimension = min(dimension, len(fit_ids) - 1)
    pca = PCA(n_components=dimension, svd_solver="randomized", random_state=seed, whiten=False)
    pca.fit(normalized[np.searchsorted(covered, fit_ids)])
    q = np.full((len(names), dimension), np.nan, dtype=np.float32)
    q[covered] = pca.transform(normalized).astype(np.float32)
    return q, available
