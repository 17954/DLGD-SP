"""AE -> diffusion -> LGD128 -> fused features -> one LightGBM decoder."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from data import gene_names, expression_graphs, read_embedding, read_pairs


# Default hyperparameters
AE = dict(width=64, layers=6, heads=4, attn_dropout=0.3)
DENOISER = dict(latent_dim=64, width=128, layers=4, heads=8, time_dim=128,
                dropout=0.05, attn_dropout=0.25)
DIFFUSION = dict(steps=500, joint=True, edge_weight=0.5, bce_weight=0.5,
                 rank_weight=0.1, edge_warmup=10)
AE_TRAIN = dict(epochs=200, batch_size=8, learning_rate=0.001, weight_decay=1e-5,
                warmup=10, eval_every=5)
DIFFUSION_TRAIN = dict(epochs=50, batch_size=4, learning_rate=0.0001, weight_decay=1e-5,
                       warmup=10, eval_every=10)
TREE = dict(rounds=300, learning_rate=0.05, max_depth=5, num_leaves=31,
            min_data_in_leaf=30, lambda_l2=5.0, semantic_gain_weight=0.5, num_threads=4)
SEMANTIC_DIM, PCA_SEED = 128, 0
EXPORT_SEED, EXPORT_BATCH, EXPORT_TIMESTEP = 42, 4, 49


def train_upstream(model, train_loader, val_loader, settings, checkpoint, architecture, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])

    def learning_rate_factor(epoch):
        warmup, epochs = settings["warmup"], settings["epochs"]
        if epoch < warmup:
            return max(1e-6, epoch / max(1, warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    best_loss = float("inf")
    is_diffusion = hasattr(model, "denoiser")
    for epoch in range(settings["epochs"]):
        model.train()
        total, count = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss, size = model.loss(batch, epoch) if is_diffusion else model.loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total, count = total + loss.item() * size, count + size
        if epoch == 0 or (epoch + 1) % settings["eval_every"] == 0 or epoch + 1 == settings["epochs"]:
            model.eval()
            val_total, val_count = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    loss, size = model.validation_loss(batch) if is_diffusion else model.loss(batch)
                    val_total, val_count = val_total + loss.item() * size, val_count + size
            val_loss = round(val_total / val_count, 8)
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(dict(model=model.state_dict(), architecture=architecture, epoch=epoch), checkpoint)
            print(f"epoch {epoch + 1}: train={total / count:.6f}, validation={val_loss:.6f}", flush=True)
        scheduler.step()


def run_upstream(args, names):
    from torch_geometric.loader import DataLoader
    from autoencoder import Autoencoder
    from diffusion import Diffusion, calibrate_scales, export_embeddings

    graphs, validation = expression_graphs(args.data / "ExpressionData.csv",
                                           args.data / "Train_set.csv", names, args.seed)
    ae_path, diffusion_path = args.output / "ae.pt", args.output / "diffusion.pt"
    if args.stage == "ae":
        if ae_path.exists():
            raise FileExistsError(ae_path)
        model = Autoencoder(len(names), **AE).to(args.device)
        train_loader = DataLoader(graphs, batch_size=AE_TRAIN["batch_size"], shuffle=True)
        val_loader = DataLoader(validation, batch_size=AE_TRAIN["batch_size"])
        train_upstream(model, train_loader, val_loader, AE_TRAIN, ae_path, dict(ae=AE), args.device)
    elif args.stage == "diffusion":
        if diffusion_path.exists():
            raise FileExistsError(diffusion_path)
        saved = torch.load(ae_path, map_location="cpu", weights_only=False)
        ae = Autoencoder(len(names), **saved["architecture"]["ae"]).to(args.device)
        ae.load_state_dict(saved["model"])
        scales = calibrate_scales(ae, DataLoader(graphs, batch_size=EXPORT_BATCH), args.device)
        model = Diffusion(ae, scales, denoiser=DENOISER, **DIFFUSION).to(args.device)
        architecture = dict(ae=saved["architecture"]["ae"], denoiser=DENOISER,
                            diffusion=DIFFUSION, scales=scales)
        train_loader = DataLoader(graphs, batch_size=DIFFUSION_TRAIN["batch_size"], shuffle=True)
        val_loader = DataLoader(validation, batch_size=DIFFUSION_TRAIN["batch_size"])
        train_upstream(model, train_loader, val_loader, DIFFUSION_TRAIN,
                       diffusion_path, architecture, args.device)
    else:
        embedding_path = args.output / "lgd128.csv"
        if embedding_path.exists():
            raise FileExistsError(embedding_path)
        saved = torch.load(diffusion_path, map_location="cpu", weights_only=False)
        architecture = saved["architecture"]
        ae = Autoencoder(len(names), **architecture["ae"])
        model = Diffusion(ae, architecture["scales"], denoiser=architecture["denoiser"],
                          **architecture["diffusion"]).to(args.device)
        model.load_state_dict(saved["model"])
        # Use a separate seed and a fixed cell order for embedding export.
        torch.manual_seed(EXPORT_SEED)
        values = export_embeddings(model, DataLoader(graphs, batch_size=EXPORT_BATCH),
                                   len(names), args.device, EXPORT_SEED, EXPORT_TIMESTEP)
        pd.DataFrame(values, index=names, columns=[f"emb_{i:03d}" for i in range(128)]).to_csv(
            embedding_path, index_label="gene")


def run_prediction(args, names):
    import decoder
    from semantic import semantic_features

    model_path = args.output / "decoder.txt"
    if model_path.exists():
        raise FileExistsError(model_path)
    embedding_path = args.lgd if args.lgd else args.output / "lgd128.csv"
    nodes = read_embedding(embedding_path, names)
    train, train_y = read_pairs(args.data / "Train_set.csv", len(names))
    val, val_y = read_pairs(args.data / "Validation_set.csv", len(names))
    fit_pairs, fit_y = np.concatenate([train, val]), np.concatenate([train_y, val_y])
    q, available = semantic_features(args.fused, names, train, SEMANTIC_DIM, PCA_SEED)
    model = decoder.fit(nodes, fit_pairs, fit_y, q, available, TREE, args.seed)
    model.save_model(str(model_path))
    # Save the semantic features and coverage mask for each gene.
    np.savez_compressed(args.output / "semantic.npz", q=q, available=available)
    candidates = args.pairs if args.pairs else args.data / "Test_set.csv"
    pairs = read_pairs(candidates, len(names), labels=False)
    logits = decoder.predict(model, nodes, pairs, q, available, TREE["num_threads"])
    scores = torch.sigmoid(torch.from_numpy(logits)).numpy()
    pd.DataFrame(dict(TF=pairs[:, 0], Target=pairs[:, 1], logit=logits, score=scores)).to_csv(
        args.output / "predictions.csv", index=False)
    # Compute metrics only when the candidate file includes labels.
    labeled = pd.read_csv(candidates)
    if "Label" in labeled:
        result = dict(auprc=float(average_precision_score(labeled.Label, scores)),
                      auroc=float(roc_auc_score(labeled.Label, scores)))
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["ae", "diffusion", "embed", "predict"])
    parser.add_argument("--data", type=Path, default=Path("Benchmark_Dataset/STRING/mHSC-L_500"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--fused", type=Path, default=Path("Semantic_Embeddings/fused1536.csv.gz"))
    parser.add_argument("--lgd", type=Path, help="Use an existing LGD128 CSV")
    parser.add_argument("--pairs", type=Path, help="Candidate TF,Target CSV; optional Label")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    names = gene_names(args.data / "Target.csv")
    if args.stage == "predict":
        run_prediction(args, names)
    else:
        run_upstream(args, names)


if __name__ == "__main__":
    main()
