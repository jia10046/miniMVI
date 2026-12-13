# miniMVI

miniMVI measures cell-type identifiability and integrates gene, exon and isoform counts for cell clustering.

[Mouse_HIPP inputs and Python examples](examples/README.md) · [Example configuration](examples/Mouse_HIPP.json)

## Install on Linux

```bash
mamba env create -f environment.yml
mamba activate miniMVI
python -m pip install --no-index --no-build-isolation --no-deps -e .
```

For identifiability only: `python -m pip install -e .`

## 1. Cell-type identifiability

**Input:** a feature × cell matrix with cell-type annotations, or a feature × cell-type template matrix.

```bash
minimvi identifiability --config examples/Mouse_HIPP.json --view gene --min-cells-per-type 30
```

### Command-line parameters

Choose one input: `--config`, `--matrix` with `--meta`, or `--templates`.

| Parameter | Default | Description |
|---|---|---|
| `--config` | — | JSON file with sample paths and label column |
| `--view` | `gene` | View from the configuration: `gene`, `exon` or `isoform` |
| `--matrix` | — | Matrix Market directory or feature × cell CSV/TSV |
| `--meta` | Required with `--matrix` | Annotation CSV/TSV with barcodes in column 1 |
| `--templates` | — | Feature × type CSV/TSV with at least two types |
| `--label-column` | JSON `label_column` or `Subtype` | Cell-type column in the annotation table |
| `--min-cells-per-type` | `1` | Minimum labeled cells per type; the example uses `30` |
| `--min-type-fraction` | `0` | Minimum fraction of labeled cells belonging to a type (0–1) |
| `--normalization` | `log1p` for cells, `none` for templates | Scale each type mean to 10,000 and apply `log1p`, or keep values unchanged |
| `--output-dir` | JSON `output_dir` or required | Output root with `--config`; exact result directory for direct input |
| `--formats` | `png` | Use `png,pdf` to add vector PDFs |
| `--no-plots` | Off | Write tables only |

**Output:** `results/Mouse_HIPP/identifiability_gene/` contains `templates.tsv`, `cells.csv` for cell inputs, two heatmaps in `figures_png/` and the four levels of scores in `identifiability.tsv`.

| Level | Metrics |
|---|---|
| Global | Minimum singular value (`I_min`), condition number (`I_cond`), geometric mean of singular values (`I_gm`) |
| Directional | Singular values, type loadings and squared loadings in the weakest subspace |
| Pairwise | Hellinger distance (`H`) and its square (`H_squared`) |
| Single type | Relative residual norm (`I_type`), residual norm and template norm |

### Plot heatmaps

```bash
minimvi plot --tables results/Mouse_HIPP/identifiability_gene --formats png,pdf
```

`--tables` specifies the directory containing `identifiability.tsv`. `--formats` selects PNG loading and Hellinger heatmaps (`png`) or PNG and PDF versions (`png,pdf`).

## 2. Three-view integration and clustering

**Input:** gene, exon and isoform count matrices and a barcode-to-cell-type annotation CSV.

```bash
minimvi run --config examples/Mouse_HIPP.json
```

### JSON parameters

Edit [Mouse_HIPP.json](examples/Mouse_HIPP.json) or pass a copy to `--config`. JSON paths are relative to the configuration file.

| Parameter | Default | Description |
|---|---|---|
| `input_root` | Required | Parent of sample folders |
| `meta_root` | Required | Directory containing `<sample>_meta.csv` |
| `output_dir` | Required | Parent directory for sample results |
| `samples` | Auto-detect | List of sample folder names; omit to discover all samples |
| `label_column` | `Subtype` | Cell-type column in the annotation CSV |
| `min_genes_per_cell` | `0` | Minimum genes detected per cell |
| `min_cells_per_type` | `30` | Minimum cells retained per type after cell filtering |
| `hvg_min_cells` | `10` | Minimum cells in which a feature is detected |
| `hvg_n_top` | `2000` | Variable features selected per view |
| `graph_pcs` | `30` | Principal components per view for graph construction |
| `graph_k` | `12` | Cells per hyperedge, including the center cell |
| `graph_seed` | `0` | Seed passed to graph PCA |
| `latent_dim` | `32` | Dimensions of the cell embedding |
| `epochs` | `1000` | Final training epoch, starting at 0 |
| `consistency_weight` | `0.3` | Weight of the cross-view consistency loss |
| `consistency_warmup` | `10` | First epoch with a consistency update |
| `seed` | `42` | Random seed for training and clustering |
| `threads` | `8` | CPU thread limit |
| `device` | `"auto"` | Training device: `"cpu"`, `"cuda"` or `"auto"` (prefer CUDA) |
| `save_models` | `false` | Save model weights to `train/model.pt` |
| `n_clusters` | `"reference"` | K-means cluster count: number of retained types or an integer ≥ 2 |
| `kmeans_n_init` | `50` | K-means initializations per representation |
| `pca_baselines` | `true` | Evaluate single-view and concatenated PCA baselines |
| `baseline_pcs` | `null` | PCA baseline dimensions; `null` uses `latent_dim` |

With `--config`, use `--input-root`, `--meta-root` and `--output-dir` to override paths relative to the working directory. `--samples` selects one or more space-separated sample names.

### Stages and outputs

Replace `run` with a stage name to run one step. Each stage writes to `results/Mouse_HIPP/<stage>/`.

| Stage | Input and operation | Main files |
|---|---|---|
| `prepare` | Align barcodes, filter cells and select variable features per view | `cells.csv`, `cell_qc.csv`, `*_features.csv`, `*_counts.npz`, `*_log.npy` |
| `weights` | Convert inverse condition numbers of the log matrices to weights summing to 3 | `weights.tsv` |
| `graph` | Construct shared neighborhoods from the three views' Poisson residual PCs | `centered_edges.npy` |
| `train` | Fit the unsupervised model using prepared views, weights and hypergraph | `encoder_latent_all.npy` (cells × 32 by default, in `cells.csv` order) |
| `evaluate` | Cluster embeddings and optional PCA baselines with K-means; compare with annotations | `clustering_assignments.csv`, `clustering_metrics.tsv` |

Clustering scores are ARI, NMI, AMI, completeness and FMI. Per-sample and mean tables are saved under `results/` as `clustering_by_sample_*.tsv` and `clustering_mean_*.tsv`.

[License](LICENSE)
