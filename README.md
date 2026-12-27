# DLGD-SP

**Decoupled Latent Graph Diffusion with Gated Semantic Priors for Directed Gene Regulatory Network Inference**

DLGD-SP predicts directed links from transcription factors (TFs) to target genes using single-cell RNA sequencing data, a partially observed regulatory network, and prior knowledge about gene function.

## Overview

1. **Latent graph diffusion.** A masked graph autoencoder learns gene representations from expression profiles and a graph built from positive training edges. For each gene, the model combines the original representation with its change during denoising.
2. **Semantic priors.** When both genes have complete embeddings, the model combines semantic and graph features. Otherwise, it marks the semantic features as missing.
3. **Directed link prediction.** A LightGBM classifier scores ordered TF–target pairs so that opposite directions can receive different scores.

## Installation

Use Python 3.11 in a clean environment. Run all commands from the repository root.

For CPU execution:

```bash
python -m pip install torch==2.1.2 "numpy>=1.24,<2"
python -m pip install --only-binary=:all: -f https://data.pyg.org/whl/torch-2.1.0+cpu.html -r requirements.txt
```

For GPU execution, install PyTorch 2.1.x and a matching [torch-scatter wheel](https://data.pyg.org/whl/) for your CUDA version, then run `python -m pip install -r requirements.txt`.

## Quick start

The default example uses [STRING / mHSC-L_500](Benchmark_Dataset/STRING/mHSC-L_500) and the bundled semantic embeddings. Run all four stages in order to train with the default hyperparameters. These may differ from the settings used for individual benchmarks.

```bash
python main.py ae
python main.py diffusion
python main.py embed
python main.py predict
```

| Stage | Task | Files written to `outputs/` |
| --- | --- | --- |
| `ae` | Train the masked autoencoder | `ae.pt` |
| `diffusion` | Train the denoiser with the autoencoder frozen | `diffusion.pt` |
| `embed` | Export 128-dimensional gene embeddings | `lgd128.csv` |
| `predict` | Fit the classifier on training and validation pairs, then score test pairs | `decoder.txt`, `semantic.npz`, `predictions.csv`, `metrics.json` |

In `predictions.csv`, use `Target.csv` to map the `TF` and `Target` indices to gene names. The `score` column gives the predicted score for each directed pair. For labeled test sets, `metrics.json` reports average precision (`auprc`) and AUROC (`auroc`).

### Run another benchmark

To run a different benchmark, select its input folder and a new output directory.

```bash
python main.py ae --data Benchmark_Dataset/Specific/mDC_500 --output outputs/specific_mdc_500
```

Repeat the command with `diffusion`, `embed`, and `predict` in place of `ae`. Keep the paths and seed unchanged across stages. Run `python main.py --help` for all options.

## Data

[Benchmark_Dataset](Benchmark_Dataset) contains 44 settings. Each cell type has two gene selection settings, TFs+500 and TFs+1000.

| Reference network | Cell types | Settings |
| --- | --- | ---: |
| [STRING](Benchmark_Dataset/STRING) | hESC, hHEP, mDC, mESC, mHSC-E, mHSC-GM, mHSC-L | 14 |
| [Non-Specific](Benchmark_Dataset/Non-Specific) | Same seven cell types | 14 |
| [Specific](Benchmark_Dataset/Specific) | Same seven cell types | 14 |
| [LOF/GOF](Benchmark_Dataset/Lofgof) | mESC | 2 |

Each setting includes an expression matrix (`ExpressionData.csv`, genes × cells), a gene-to-index mapping (`Target.csv`), and three fixed edge splits (`Train_set.csv`, `Validation_set.csv`, `Test_set.csv`). Each split contains zero-based `TF` and `Target` indices and a binary `Label`.

Expression matrices and gene mappings follow [GENELink](https://github.com/zpliulab/GENELink). The Specific benchmarks use [GMAMLink](https://github.com/zakuro5/GMAMLink) splits. In the other three networks, each gene pair belongs to only one split, regardless of direction.

### Semantic embeddings

[Semantic_Embeddings](Semantic_Embeddings) contains a shared table of 5,804 genes. Each 1,536-dimensional vector combines three 512-dimensional blocks derived from GenePT text embeddings, scGPT gene embeddings, and Gene Ontology annotations. The program reads `fused1536.csv.gz` directly.

## Project structure

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Default hyperparameters and commands for all four stages |
| [data.py](data.py) | Input loading and graph construction |
| [autoencoder.py](autoencoder.py) | Masked gene expression reconstruction |
| [layers.py](layers.py) | Graph attention and message passing |
| [denoiser.py](denoiser.py) | Timestep-conditioned denoising network |
| [diffusion.py](diffusion.py) | Diffusion training, reverse sampling, and embedding export |
| [semantic.py](semantic.py) | Gene matching, normalization, and PCA |
| [decoder.py](decoder.py) | Ordered gene-pair features and LightGBM scoring |

## Acknowledgements

Parts of the graph autoencoder and diffusion code are adapted from [LatentGraphDiffusion](https://github.com/zhouc20/LatentGraphDiffusion).

## License

The [MIT license](LICENSE) covers the software. Benchmark data and semantic embeddings remain subject to their respective source terms.
