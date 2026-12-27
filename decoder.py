"""One randomized LightGBM model for directed gene-pair scoring."""

import numpy as np
import lightgbm as lgb


def pair_features(nodes, pairs):
    source, target = nodes[pairs[:, 0]], nodes[pairs[:, 1]]
    return np.concatenate([source, target, source * target, source - target], axis=1).astype(np.float32)


def features(nodes, pairs, semantic=None, available=None):
    blocks = []
    if nodes is not None:
        blocks.append(pair_features(nodes, pairs))
    if semantic is not None:
        block = np.full((len(pairs), 4 * semantic.shape[1]), np.nan, dtype=np.float32)
        covered = available[pairs].all(axis=1)
        block[covered] = pair_features(semantic, pairs[covered])
        blocks.append(block)
    return np.concatenate(blocks, axis=1)


def fit(nodes, pairs, labels, semantic, available, settings, seed=0):
    x = features(nodes, pairs, semantic, available)
    positive, negative = (labels == 1).sum(), (labels == 0).sum()
    if not positive or not negative:
        raise ValueError("Both binary labels are required")
    settings = settings.copy()
    rounds = settings.pop("rounds")
    gain = settings.pop("semantic_gain_weight")
    params = dict(objective="binary", max_bin=127, bagging_fraction=0.9, bagging_freq=1,
                  feature_fraction=0.8, scale_pos_weight=float(np.sqrt(negative / positive)),
                  seed=seed, extra_trees=True, extra_seed=seed, deterministic=True,
                  force_col_wise=True, verbosity=-1, **settings)
    names = []
    if nodes is not None:
        names += [f"{b}_{i:03d}" for b in ("source", "target", "product", "signed_diff")
                  for i in range(nodes.shape[1])]
    if semantic is not None:
        names += [f"semantic_{b}_{i:03d}" for b in ("source", "target", "product", "signed_diff")
                  for i in range(semantic.shape[1])]
        structural_width = 0 if nodes is None else 4 * nodes.shape[1]
        if nodes is None or gain != 1:
            params["feature_contri"] = [1.0] * structural_width + [gain] * (4 * semantic.shape[1])
    return lgb.train(params, lgb.Dataset(x, label=labels, feature_name=names), num_boost_round=rounds)


def predict(model, nodes, pairs, semantic=None, available=None, threads=4):
    scores = []
    for start in range(0, len(pairs), 16384):
        x = features(nodes, pairs[start:start + 16384], semantic, available)
        scores.append(model.predict(x, raw_score=True, num_threads=threads).astype(np.float32))
    return np.concatenate(scores)
