"""Time-conditioned node/edge denoiser used by latent diffusion."""

from torch import nn
from torch.nn import functional as F
from layers import GraphAttention, GraphLayer, timestep_embedding


class DenoisingLayer(GraphLayer):
    def __init__(self, width, heads, time_dim, dropout, attn_dropout):
        super().__init__(width, heads, dropout, attn_dropout, time_dim=time_dim)
        # The second attention layer uses no edge bias or attention dropout.
        self.cross_attention = GraphAttention(width, heads, edge_bias=False)
        self.O_h2, self.O_e2 = nn.Linear(width, width), nn.Linear(width, width)
        self.FFN_h_layer3 = nn.Linear(width, 2 * width)
        self.FFN_h_layer4 = nn.Linear(2 * width, width)
        self.norm3_h, self.norm3_e = nn.LayerNorm(width), nn.LayerNorm(width)
        self.norm4_h = nn.LayerNorm(width)

    def forward(self, h, e, edge_index, time):
        h, e = super().forward(h, e, edge_index, time)
        attention_h, attention_e = self.cross_attention(h, e, edge_index)
        h = self.norm3_h(h + self.O_h2(F.dropout(attention_h, self.dropout, self.training)))
        e = self.norm3_e(self.O_e2(F.dropout(attention_e, self.dropout, self.training)) + e)
        feedforward = F.dropout(F.relu(self.FFN_h_layer3(h)), self.dropout, self.training)
        return self.norm4_h(h + self.FFN_h_layer4(feedforward)), e


class Denoiser(nn.Module):
    def __init__(self, latent_dim=64, width=128, layers=4, heads=8,
                 time_dim=128, dropout=0.05, attn_dropout=0.25):
        super().__init__()
        self.time_dim = time_dim
        self.node_in_mlp = nn.Sequential(nn.Linear(latent_dim, 2 * width), nn.ReLU(),
                                        nn.Linear(2 * width, width))
        self.edge_in_mlp = nn.Sequential(nn.Linear(latent_dim, 2 * width), nn.ReLU(),
                                        nn.Linear(2 * width, width))
        self.norm_in_h, self.norm_in_e = nn.LayerNorm(width), nn.LayerNorm(width)
        self.temb_layer = nn.Sequential(nn.Linear(time_dim, 2 * time_dim), nn.ReLU(),
                                       nn.Linear(2 * time_dim, time_dim))
        self.denoising_layers = nn.ModuleList([
            DenoisingLayer(width, heads, time_dim, dropout, attn_dropout) for _ in range(layers)
        ])
        self.self_attn_layers = nn.ModuleList([
            GraphLayer(width, heads, dropout, attn_dropout, time_dim=time_dim)
            for _ in range(layers)
        ])
        self.final_layer_node = nn.Sequential(nn.Linear(width, 2 * latent_dim), nn.ReLU(),
                                             nn.Linear(2 * latent_dim, latent_dim))
        self.final_layer_edge = nn.Sequential(nn.Linear(width, 2 * latent_dim), nn.ReLU(),
                                             nn.Linear(2 * latent_dim, latent_dim))

    def forward(self, h, e, edge_index, batch_index, t):
        h = self.norm_in_h(self.node_in_mlp(h))
        e = self.norm_in_e(self.edge_in_mlp(e))
        time = self.temb_layer(timestep_embedding(t, self.time_dim))
        time = time[batch_index], time[batch_index[edge_index[0]]]
        for denoise, attention in zip(self.denoising_layers, self.self_attn_layers):
            h, e = denoise(h, e, edge_index, time)
            h, e = attention(h, e, edge_index, time)
        return self.final_layer_node(h), self.final_layer_edge(e)
