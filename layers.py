"""The graph attention and residual layer used by AE and diffusion."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch_scatter import scatter_add


class GraphAttention(nn.Module):
    def __init__(self, width, heads, dropout=0.0, reweight=False, edge_bias=True):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.dropout, self.edge_bias = dropout, edge_bias
        self.Q = nn.Linear(width, width)
        self.K = nn.Linear(width, width, bias=False)
        self.E = nn.Linear(width, width * (2 if edge_bias else 1))
        self.V = nn.Linear(width, width, bias=False)
        for layer in (self.Q, self.K, self.E, self.V):
            nn.init.xavier_normal_(layer.weight)
        if reweight:
            self.Aw = nn.Parameter(torch.zeros(self.head_dim, heads, 1))
            self.VeRow = nn.Parameter(torch.zeros(self.head_dim, heads, self.head_dim))
            nn.init.xavier_normal_(self.Aw)
            nn.init.xavier_normal_(self.VeRow)
        else:
            self.register_parameter("Aw", None)
            self.register_parameter("VeRow", None)

    def forward(self, h, e, edge_index):
        source, target = edge_index
        q = self.Q(h).view(-1, self.heads, self.head_dim)
        k = self.K(h).view(-1, self.heads, self.head_dim)
        v = self.V(h).view(-1, self.heads, self.head_dim)
        edge = self.E(e).view(len(e), self.heads, -1)
        weight = edge[:, :, :self.head_dim]
        score = k[source] * q[target] * weight
        score = torch.sqrt(F.relu(score).clamp_min(1e-8)) - torch.sqrt(
            F.relu(-score).clamp_min(1e-8)
        )
        if self.edge_bias:
            score = score + edge[:, :, self.head_dim:]
        score = F.relu(score)
        attention = (torch.einsum("ehd,dhc->ehc", score, self.Aw)
                     if self.Aw is not None else score.sum(-1, keepdim=True))
        attention = (attention / math.sqrt(self.head_dim)).clamp(-5, 5).exp()
        # Add 1 to the attention denominator before normalization.
        attention = attention / (scatter_add(
            attention, target, dim=0, dim_size=len(h)
        )[target] + 1.0)
        attention = F.dropout(attention, self.dropout, self.training)
        node_message = scatter_add(v[source] * attention, target, dim=0, dim_size=len(h))
        edge_message = (torch.einsum("ehd,dhc->ehc", score, self.VeRow)
                        if self.VeRow is not None else score)
        node_message = node_message + scatter_add(
            edge_message * attention, target, dim=0, dim_size=len(h)
        )
        return node_message.flatten(1), score.flatten(1)


class GINE(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin_edge = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.ReLU(),
                                 nn.Linear(2 * width, width))

    def forward(self, h, e, edge_index):
        source, target = edge_index
        messages = F.relu(h[source] + self.lin_edge(e))
        aggregate = scatter_add(messages, target, dim=0, dim_size=len(h))
        return self.mlp(h + aggregate)


class GraphLayer(nn.Module):
    def __init__(self, width, heads, dropout, attn_dropout, ae=False, time_dim=0):
        super().__init__()
        self.dropout = dropout
        self.attention = GraphAttention(width, heads, attn_dropout, reweight=ae)
        self.mpnn = GINE(width) if ae else None
        if time_dim:
            self.temb_proj_h = nn.Linear(time_dim, width)
            self.temb_proj_e = nn.Linear(time_dim, width)
        self.O_h = nn.Linear(width, width)
        self.O_e = nn.Linear(width, width)
        norm = nn.BatchNorm1d if ae else nn.LayerNorm
        self.norm1_h, self.norm1_e = norm(width), norm(width)
        self.FFN_h_layer1 = nn.Linear(width, 2 * width)
        self.FFN_h_layer2 = nn.Linear(2 * width, width)
        self.norm2_h = norm(width)

    def forward(self, h, e, edge_index, time=None):
        skip_h, skip_e = h, e
        if time is not None:
            h = h + self.temb_proj_h(F.relu(time[0]))
            e = e + self.temb_proj_e(F.relu(time[1]))
        attention_h, attention_e = self.attention(h, e, edge_index)
        out_h = self.O_h(F.dropout(attention_h, self.dropout, self.training))
        out_e = self.O_e(F.dropout(attention_e, self.dropout, self.training))
        if self.mpnn is not None:
            out_h = out_h + self.mpnn(h, e, edge_index)
        h, e = self.norm1_h(skip_h + out_h), self.norm1_e(out_e + skip_e)
        feedforward = self.FFN_h_layer1(h)
        feedforward = F.dropout(F.relu(feedforward), self.dropout, self.training)
        h = self.norm2_h(h + self.FFN_h_layer2(feedforward))
        return h, e


def timestep_embedding(t, width):
    half = width // 2
    frequencies = torch.exp(torch.arange(half, dtype=torch.float32) *
                            (-math.log(10000) / (half - 1))).to(t.device)
    angles = t.float()[:, None] * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)
