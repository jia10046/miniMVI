# miniMVI

miniMVI measures cell-type identifiability in one expression matrix and integrates gene, exon and isoform counts for cell clustering. The two analyses run independently.

## Install on Linux

From the project root, install the full environment (NVIDIA GPU):

```bash
mamba env create -f environment.yml
mamba activate miniMVI
python -m pip install --no-index --no-build-isolation --no-deps -e .
```

For identifiability alone, use `python -m pip install -e .` in a Python environment. No GPU or model training is required.

## 1. Cell-type identifiability

**Input:** one feature × cell matrix and cell-type annotations, or a precomputed feature × cell-type template matrix. The bundled [Mouse_HIPP](examples/README.md) example uses gene counts:

```bash
minimvi identifiability --config examples/Mouse_HIPP.json --view gene --min-cells-per-type 30
```

The command averages features within each type, scales each mean profile to 10,000 and applies `log1p`. It does not select highly variable features or use the integrated embedding.

**Output:** `results/Mouse_HIPP/identifiability_gene/identifiability.tsv` contains all four levels. Filter by `level` and `metric`; scores are in `value`.

| Level | Measures |
|---|---|
| Global | Minimum singular value (`I_min`), condition number (`I_cond`) and geometric mean of singular values (`I_gm`) |
| Directional | Singular values, cell-type loadings and squared loading in the weakest subspace |
| Pairwise | Hellinger distance (`H`) and its square (`H_squared`) for each pair of types |
| Single type | Fraction of each template's norm unexplained by the other types (`I_type`), residual and template norms |

The same directory contains `templates.tsv`, `cells.csv` for cell-level input, and two PNG heatmaps under `figures_png/`. To add vector PDFs from the saved table:

```bash
minimvi plot --tables results/Mouse_HIPP/identifiability_gene --formats png,pdf
```

## 2. Three-view integration and clustering

**Input:** gene, exon and isoform count matrices and a barcode-to-cell-type annotation table. The model uses all retained cells without a train/test split. Annotations determine cell eligibility, the default number of clusters and evaluation scores, not training targets.

```bash
minimvi run --config examples/Mouse_HIPP.json
```

**Output:** each stage writes to `results/Mouse_HIPP/<stage>/`. To run a single stage, replace `run` with its name. Run prerequisites first.

| Stage | Input and operation | Main files |
|---|---|---|
| `prepare` | Align barcodes, filter cells and select variable features per view | `cells.csv`, `cell_qc.csv`, `*_features.csv`, `*_counts.npz`, `*_log.npy` |
| `weights` | Convert inverse condition numbers of the log matrices to weights summing to 3 | `weights.tsv` |
| `graph` | Construct shared neighborhoods from the three views' Poisson residual PCs | `centered_edges.npy` |
| `train` | Fit the unsupervised model using prepared views, weights and hypergraph | `encoder_latent_all.npy` (cells × 32 by default, in `cells.csv` order) |
| `evaluate` | Cluster embeddings and optional PCA baselines with K-means; compare with annotations | `clustering_assignments.csv`, `clustering_metrics.tsv` |

Clustering scores are ARI, NMI, AMI, completeness and FMI. Per-sample and mean tables are saved under `results/` as `clustering_by_sample_*.tsv` and `clustering_mean_*.tsv`.

[Input formats and parameter reference](examples/README.md) · [Mouse_HIPP configuration](examples/Mouse_HIPP.json) · [License](LICENSE)
