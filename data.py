"""Read expression, fixed edge splits and gene-aligned embeddings."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def gene_names(path):
    frame = pd.read_csv(path)
    if not {"Gene", "index"}.issubset(frame.columns):
        raise ValueError("Target.csv must have Gene,index columns in zero-based row order")
    names = frame.Gene.astype(str).tolist()
    if (frame.Gene.isna().any() or len(set(n.strip().upper() for n in names)) != len(names)
            or not np.array_equal(frame["index"], np.arange(len(names)))):
        raise ValueError("Invalid gene identities or row order in Target.csv")
    return names


def read_pairs(path, num_genes, labels=True):
    columns = ["TF", "Target", "Label"] if labels else ["TF", "Target"]
    values = pd.read_csv(path, usecols=columns)[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Edge indices and labels must be finite integers")
    values = values.astype(np.int64)
    pairs = values[:, :2]
    if len(pairs) == 0 or pairs.min() < 0 or pairs.max() >= num_genes:
        raise ValueError("Edge indices do not match Target.csv")
    if labels and set(values[:, 2]) != {0, 1}:
        raise ValueError("Both binary labels are required")
    return (pairs, values[:, 2]) if labels else pairs


def expression_graphs(expression_path, train_path, names, seed=0):
    import torch
    from torch_geometric.data import Data

    expression = pd.read_csv(expression_path, index_col=0)
    raw = expression.to_numpy(np.float32)
    if raw.shape[0] != len(names) or not np.isfinite(raw).all():
        raise ValueError("Expression rows must follow Target.csv")
    ids = expression.index.astype(str).tolist()
    if set(ids) == set(names) and ids != names:
        raise ValueError("Expression gene order differs from Target.csv")
    normalized = StandardScaler().fit_transform(raw.T).T.astype(np.float32)
    pairs, labels = read_pairs(train_path, len(names))
    positive = {(int(i), int(j)) for i, j in pairs[labels == 1] if i != j}
    positive |= {(j, i) for i, j in positive}
    if not positive:
        raise ValueError("No positive Train edges")
    edges = torch.tensor(np.asarray(sorted(positive), dtype=np.int64).T)
    graphs = [Data(x=torch.tensor(normalized[:, i:i + 1]), edge_index=edges,
                   edge_attr=torch.zeros(edges.shape[1], dtype=torch.long), num_nodes=len(names))
              for i in range(raw.shape[1])]
    # Use a subset of expression cells to monitor reconstruction during training.
    order = np.random.default_rng(seed).permutation(len(graphs))
    validation = order[int(0.8 * len(graphs)):int(0.9 * len(graphs))]
    if len(validation) == 0:
        raise ValueError("Too few expression cells for reconstruction validation")
    return graphs, [graphs[i] for i in validation]


def read_embedding(path, names):
    frame = pd.read_csv(path, index_col=0)
    ids = frame.index.astype(str).tolist()
    if ids != names and ids != [f"gene_{i:04d}" for i in range(len(names))]:
        raise ValueError("LGD rows must follow Target.csv")
    values = frame.to_numpy(np.float32)
    if values.shape != (len(names), 128) or not np.isfinite(values).all():
        raise ValueError("Expected finite LGD128 embeddings")
    return values
