"""Latent diffusion training and LGD128 export."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from denoiser import Denoiser


class Diffusion(nn.Module):
    def __init__(self, autoencoder, scales, steps=500, joint=True, denoiser=None,
                 edge_weight=0.5, bce_weight=0.5, rank_weight=0.1, edge_warmup=10):
        super().__init__()
        self.ae = autoencoder.eval().requires_grad_(False)
        self.denoiser = Denoiser(**(denoiser or {}))
        self.steps, self.joint = steps, joint
        self.latent_scale, self.edge_scale = scales
        self.edge_weight, self.bce_weight = edge_weight, bce_weight
        self.rank_weight, self.edge_warmup = rank_weight, edge_warmup
        # Interpolate linearly between the square roots of the endpoint beta values.
        beta = torch.linspace(0.0001 ** 0.5, 0.02 ** 0.5, steps, dtype=torch.float64).square().numpy()
        alpha = 1.0 - beta
        cumulative = np.cumprod(alpha)
        previous = np.append(1.0, cumulative[:-1])
        variance = beta * (1.0 - previous) / (1.0 - cumulative)
        schedule = dict(
            sqrt_alpha=np.sqrt(cumulative), sqrt_one_minus=np.sqrt(1.0 - cumulative),
            sqrt_recip=np.sqrt(1.0 / cumulative), sqrt_recipm1=np.sqrt(1.0 / cumulative - 1),
            mean1=beta * np.sqrt(previous) / (1.0 - cumulative),
            mean2=(1.0 - previous) * np.sqrt(alpha) / (1.0 - cumulative),
            log_variance=np.log(np.maximum(variance, 1e-20)),
        )
        for name, values in schedule.items():
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32))

    @torch.no_grad()
    def encode(self, batch):
        self.ae.eval()
        h, e = self.ae(batch)
        return h * self.latent_scale, e * self.edge_scale if self.joint else e

    def add_noise(self, clean, noise, t, index):
        return (self.sqrt_alpha[t][index, None] * clean +
                self.sqrt_one_minus[t][index, None] * noise)

    def predict_clean(self, noisy, predicted_noise, t, index):
        return (self.sqrt_recip[t][index, None] * noisy -
                self.sqrt_recipm1[t][index, None] * predicted_noise)

    def edge_loss(self, h, batch):
        """BCE and softplus ranking on Train-message edges, one negative per positive."""
        if self.bce_weight == 0 and self.rank_weight == 0:
            return h.sum() * 0.0
        edges = batch.edge_index
        if edges.shape[1] > 4096:
            edges = edges[:, torch.randperm(edges.shape[1], device=h.device)[:4096]]
        source, positive = edges
        graph = batch.batch[source]
        counts = (batch.ptr[1:] - batch.ptr[:-1])[graph]
        starts = batch.ptr[graph]
        negative = starts + (torch.rand(len(source), device=h.device) * counts.float()).long()
        known = (batch.edge_index[0] * len(h) + batch.edge_index[1]).unique()
        for _ in range(16):
            invalid = (negative == source) | torch.isin(source * len(h) + negative, known)
            if not invalid.any():
                break
            negative[invalid] = starts[invalid] + (
                torch.rand(int(invalid.sum()), device=h.device) * counts[invalid].float()
            ).long()
        invalid = (negative == source) | torch.isin(source * len(h) + negative, known)
        # After 16 retries, fall back to the next node in the same graph.
        negative[invalid] = starts[invalid] + (source[invalid] - starts[invalid] + 1) % counts[invalid]
        positive_score = (h[source] * h[positive]).sum(-1) / h.shape[1] ** 0.5
        negative_score = (h[source] * h[negative]).sum(-1) / h.shape[1] ** 0.5
        scores = torch.cat([positive_score, negative_score])
        labels = torch.cat([torch.ones_like(positive_score), torch.zeros_like(negative_score)])
        bce = F.binary_cross_entropy_with_logits(scores, labels)
        rank = F.softplus(1.0 - (positive_score - negative_score)).mean()
        return self.bce_weight * bce + self.rank_weight * rank

    def loss(self, batch, epoch=0):
        t = torch.randint(self.steps, (batch.num_graphs,), device=batch.x.device)
        clean_h, clean_e = self.encode(batch)
        clean = torch.cat([clean_h, clean_e]) if self.joint else clean_h
        index = (torch.cat([batch.batch, batch.batch[batch.edge_index[0]]])
                 if self.joint else batch.batch)
        noise = torch.randn_like(clean)
        noisy = self.add_noise(clean, noise, t, index)
        h, e = noisy[:batch.num_nodes], noisy[batch.num_nodes:] if self.joint else clean_e
        predicted_h, predicted_e = self.denoiser(h, e, batch.edge_index, batch.batch, t)
        prediction = torch.cat([predicted_h, predicted_e]) if self.joint else predicted_h
        squared_error = F.mse_loss(prediction, noise, reduction="none").mean(1)
        loss = squared_error[:batch.num_nodes].mean()
        if self.joint:
            loss = loss + self.edge_weight * squared_error[batch.num_nodes:].mean()
        predicted_clean = self.predict_clean(noisy, prediction, t, index)[:batch.num_nodes]
        # Report expression reconstruction error without backpropagating through it.
        with torch.no_grad():
            expression = self.ae.decode_node_value(predicted_clean / self.latent_scale)
            expression_loss = F.mse_loss(expression, batch.x)
        warmup = min(1.0, epoch / self.edge_warmup) if self.edge_warmup else 1.0
        return loss + expression_loss + warmup * self.edge_loss(predicted_clean, batch), batch.num_nodes

    @torch.no_grad()
    def sample(self, batch, h, e, reverse_steps):
        index = (torch.cat([batch.batch, batch.batch[batch.edge_index[0]]])
                 if self.joint else batch.batch)
        for step in reversed(range(reverse_steps)):
            t = torch.full((batch.num_graphs,), step, device=h.device, dtype=torch.long)
            noisy = torch.cat([h, e]) if self.joint else h
            predicted_h, predicted_e = self.denoiser(h, e, batch.edge_index, batch.batch, t)
            prediction = torch.cat([predicted_h, predicted_e]) if self.joint else predicted_h
            clean = self.predict_clean(noisy, prediction, t, index)
            mean = self.mean1[t][index, None] * clean + self.mean2[t][index, None] * noisy
            noise = torch.randn_like(mean)
            value = mean + (step != 0) * (0.5 * self.log_variance[t][index, None]).exp() * noise
            h = value[:batch.num_nodes]
            e = value[batch.num_nodes:] if self.joint else predicted_e
        return h, e

    @torch.no_grad()
    def validation_loss(self, batch):
        clean_h, clean_e = self.encode(batch)
        shape = (len(clean_h) + len(clean_e), clean_h.shape[1]) if self.joint else clean_h.shape
        noisy = torch.randn(shape, device=clean_h.device)
        h, e = noisy[:batch.num_nodes], noisy[batch.num_nodes:] if self.joint else clean_e
        h, _ = self.sample(batch, h, e, self.steps)
        expression = self.ae.decode_node_value(h / self.latent_scale)
        return F.mse_loss(expression, batch.x), batch.num_nodes

    @torch.no_grad()
    def embedding(self, batch, generator, timestep=49):
        clean, e = self.encode(batch)
        t = torch.full((batch.num_graphs,), timestep, device=clean.device, dtype=torch.long)
        noise = torch.randn(clean.shape, device=clean.device, generator=generator)
        h = self.add_noise(clean, noise, t, batch.batch)
        # Add noise to node states only and start the reverse pass one step earlier.
        denoised, _ = self.sample(batch, h, e, timestep)
        return torch.cat([clean, denoised - clean], dim=-1)


@torch.no_grad()
def calibrate_scales(ae, loader, device):
    """Inverse population standard deviations of AE node and edge latents."""
    ae.eval()
    totals = np.zeros((2, 3), dtype=np.float64)
    for batch in loader:
        for row, values in enumerate(ae(batch.to(device))):
            values = values.double()
            totals[row] += [values.numel(), values.sum().item(), values.square().sum().item()]
    variance = totals[:, 2] / totals[:, 0] - (totals[:, 1] / totals[:, 0]) ** 2
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("AE latent variance must be finite and positive")
    return (1.0 / np.sqrt(variance)).tolist()


@torch.no_grad()
def export_embeddings(model, loader, num_genes, device, seed=42, timestep=49):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    total, cells = None, 0
    for batch in loader:
        values = model.embedding(batch.to(device), generator, timestep)
        values = values.reshape(batch.num_graphs, num_genes, -1)
        batch_sum = values.sum(0).cpu().double()
        total = batch_sum if total is None else total + batch_sum
        cells += batch.num_graphs
    return (total / cells).float().numpy()
