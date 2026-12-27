"""Masked expression autoencoder on the Train-positive graph."""

import torch
from torch import nn
from torch.nn import functional as F
from layers import GraphLayer


class Autoencoder(nn.Module):
    def __init__(self, num_genes, width=64, layers=6, heads=4, attn_dropout=0.3):
        super().__init__()
        self.expression_encoder = nn.Linear(1, width)
        self.gene_embedding = nn.Embedding(num_genes, width)
        self.edge_embedding = nn.Embedding(1, width, padding_idx=0)
        self.node_in_mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.ReLU(),
                                        nn.Linear(2 * width, width))
        self.edge_in_mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.ReLU(),
                                        nn.Linear(2 * width, width))
        self.norm_in_h, self.norm_in_e = nn.BatchNorm1d(width), nn.BatchNorm1d(width)
        self.GTE_layers = nn.ModuleList([
            GraphLayer(width, heads, 0.0, attn_dropout, ae=True) for _ in range(layers)
        ])
        self.final_layer_node = nn.Sequential(nn.Linear(width, 2 * width), nn.ReLU(),
                                             nn.Linear(2 * width, width))
        self.final_layer_edge = nn.Sequential(nn.Linear(width, 2 * width), nn.ReLU(),
                                             nn.Linear(2 * width, width))
        self.decode_node_value = nn.Linear(width, 1)

    def forward(self, batch, expression=None):
        x = batch.x if expression is None else expression
        genes = torch.arange(batch.num_nodes, device=x.device) - batch.ptr[batch.batch]
        h = self.expression_encoder(x) + self.gene_embedding(genes)
        e = self.edge_embedding(batch.edge_attr)
        h, e = self.norm_in_h(self.node_in_mlp(h)), self.norm_in_e(self.edge_in_mlp(e))
        for layer in self.GTE_layers:
            h, e = layer(h, e, batch.edge_index)
        return self.final_layer_node(h), self.final_layer_edge(e)

    def loss(self, batch, mask_probability=0.15):
        mask = torch.rand(batch.num_nodes, device=batch.x.device) < mask_probability
        if not mask.any():
            mask[torch.randint(batch.num_nodes, (1,), device=batch.x.device)] = True
        masked = batch.x.clone()
        masked[mask] = 0.0
        h, _ = self(batch, masked)
        prediction = self.decode_node_value(h)
        return F.mse_loss(prediction[mask], batch.x[mask]), int(mask.sum())
