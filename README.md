# miniMVI

[中文运行说明](QUICKSTART.zh.md) · [Mouse configuration](examples/mouse_paper.json) · [Example matrices](examples/mouse_demo/)

miniMVI integrates **gene, exon and isoform counts for the same single cells**, one sample at a time. It starts from expression matrices, not FASTQ, BAM or GTF. It does not quantify reads or annotate cell types. The mouse paper profile uses all retained cells, a shared Poisson-residual kNN hypergraph (K=12 **including** the center), and a 32-dimensional encoder representation. There is no train/test split or separate supervised pretraining stage.

## Install and try the three-matrix example

In a fresh Python environment, from this directory:

```bash
python -m pip install -e ".[train]"
minimvi run --config examples/demo.json
```

The included [example inputs](examples/mouse_demo/) contain 144 **synthetic** cells in four types. The barcode order differs between views. This small CPU run uses 64 selected features/view and stops at epoch 12; it checks the workflow and is not biological evidence. To regenerate the inputs elsewhere: `python examples/make_demo.py --out /new/path`. For GPU training use a CUDA-capable PyTorch installation. For expression identifiability analysis alone, `python -m pip install -e .` is sufficient (no PyTorch, Scanpy or scikit-misc needed). If Seurat-v3 reports a NumPy dtype ABI mismatch, install compatible NumPy and scikit-misc binaries in the same environment; that error is not a feature-filtering problem.

## Input contract and mouse reproduction

For the versions used in the Python 3.9 synthetic CPU check, see [constraints-tested-py39.txt](constraints-tested-py39.txt). To request those versions in a compatible fresh Python 3.9 environment, run `python -m pip install -c constraints-tested-py39.txt -e ".[train]"`.

```text
input_root/P14_SC_M5_HPC/SC_output/
  gene/     matrix.mtx   features.tsv   barcodes.tsv
  exon/     matrix.mtx   features.tsv   barcodes.tsv
  isoform/  matrix.mtx   features.tsv   barcodes.tsv
meta_root/P14_SC_M5_HPC_meta.csv
```

Each Matrix Market file is **features × cells**, with finite, nonnegative unnormalized counts (prefer integer counts; fractional count estimates are not silently rounded). Do not supply CPM, log-transformed matrices or preselected HVGs. TSVs have no header; their first columns must contain unique identifiers and correspond to the matrix axes. Each of these files may also have a `.gz` suffix. The metadata CSV has a header: its first column is the unique barcode, and `label_column` names the cell-type annotation, e.g. `barcode,Subtype`. Use empty fields for missing labels. Cell order and feature order need not agree across views, but barcode strings must match exactly; barcode suffixes are not stripped.

Edit the three paths in [examples/mouse_paper.json](examples/mouse_paper.json). Relative paths resolve **against the JSON file**, not the shell working directory. For the mouse paper, point `input_root` to the existing `07_single_cell_quantification_splisoquant_exon` directory containing the sample folders, and `meta_root` to the corresponding mouse `meta` directory. This profile uses direct exon counts. The real matrices are user-supplied, not distributed with the package.

```bash
# One real sample, once paths are set
minimvi run --config examples/mouse_paper.json --samples P14_SC_M5_HPC
# All detected sample folders, one model per sample (not a pooled model)
minimvi run --config examples/mouse_paper.json
```

You may also pass `--input-root PATH --meta-root PATH --output-dir PATH` to any integration stage instead of editing the JSON. Relative command-line paths use the current directory. For example:

```bash
minimvi run --config examples/mouse_paper.json --samples P14_SC_M5_HPC \
  --input-root "$MOUSE_MATRIX_ROOT" --meta-root "$MOUSE_META_ROOT" \
  --output-dir results/mouse_paper
```

`run` stops after clustering evaluation. Identifiability is a separate command. Alternatively run individual stages:

| Stage | Operation and output per sample |
|---|---|
| `prepare` | Intersect and sort barcodes. Apply gene-level cell QC, exclude unlabeled cells and types below the minimum size. Use all retained cells. Select Seurat-v3 HVGs per view on raw counts; keep both those counts and log1p inputs (library normalization to 10,000 **before** subsetting). No MinMax scaling. Save `cell_qc.csv`, `cells.csv`, feature names and matrices. |
| `weights` | From each uncentered processed log matrix compute the ratio of the largest to smallest numerically positive singular value. Normalize inverse ratios to sum to three. Save `weights.tsv`. |
| `graph` | Per view fit feature-specific Poisson rates with exposure = number of detected selected features + 1; clip Pearson residuals at ±√N, standardize features and clip at ±10. PCA, row-normalize each view, concatenate equally scaled blocks, then find Euclidean neighbors. Save `centered_edges.npy` (zero-based row indices in `prepare/cells.csv`; each row lists its center first). |
| `train` | The three HGNN+ branches consume **log inputs**, not residuals, on the same hypergraph. Train the VCDN autoencoder using view-weighted reconstruction and same-cell cross-view consistency. Save only the final `train/encoder_latent_all.npy` (rows follow `prepare/cells.csv`) and optionally model weights. No cell-type targets, epoch metrics or embedding plots. |
| `evaluate` | Cluster the final latent with K-means. Optionally apply the same clustering rule to gene, exon, isoform and concatenated HVG PCA baselines. Save assignments and ARI, NMI, AMI, completeness and FMI to `evaluate/`, plus per-sample and across-sample means at the output root. |

```bash
cfg=examples/mouse_paper.json
for stage in prepare weights graph train evaluate; do
    minimvi "$stage" --config "$cfg" --samples P14_SC_M5_HPC || break
done
```

**Interpretation.** Cell types select the annotated cohort and define the reference groups for assessment, never the encoder loss or neighbor distances. By default the number of K-means clusters is the number of retained reference types, **not** the graph K. These are within-sample recovery scores conditional on that cluster count, not held-out generalization. The bundled PCA baselines compare at matched dimension; this command does not run external competitors.

## Independent identifiability analysis (Figures 2d and 2e)

This command analyzes **one** sample and **one** expression matrix or precomputed template. It does not run HVG selection, training, concatenation, latent-space analysis or clustering. Only the base installation is needed: `python -m pip install -e .`.

```bash
# One expression matrix + annotation. Works with the bundled synthetic example.
minimvi identifiability \
  --matrix examples/mouse_demo/matrices/DemoMouse/SC_output/gene \
  --meta examples/mouse_demo/meta/DemoMouse_meta.csv --label-column Subtype \
  --output-dir results/demo_gene

# Precomputed B: no cell metadata or further normalization by default
minimvi identifiability --templates results/demo_gene/templates.tsv \
  --output-dir results/from_templates --formats png,pdf

# Or use an existing sample layout. This reads only the requested view.
minimvi identifiability --config examples/demo.json --view exon --samples DemoMouse

# Redraw without looking up the original input or re-running a model
minimvi plot --tables results/demo_gene --formats png,pdf
```

Choose exactly one input mode. Use a **new** output directory per input/setting; repeating a matching command reuses completed tables.

- `--matrix`: Matrix Market **directory** (the three files described above, for one view only) or CSV/TSV with one row per feature, first column feature ID and remaining column headers equal to cell barcodes. Provide `--meta` CSV/TSV with barcodes in column 1 and cell types in `--label-column` (default `Subtype`). Identifiers must be unique. Missing or empty labels are excluded. The string `Unknown` is a label. Prefer sparse Matrix Market for large data.
- `--templates`: a features × cell types CSV/TSV with feature IDs in column 1 and type names in the header. Pass the actual B for analysis. No cell metadata or cell filtering. All expression/template entries must be finite and nonnegative. Tables can be gzip compressed.
- `--config`: reuse only paths, samples and the label column from the integration profile. `--view` is `gene` (default), `exon` or `isoform`. Path overrides work as above. Tables go under `output_dir/<sample>/identifiability_<view>/`. There is no intersection with other views and no implicit integration QC.

For cell-level input, keep types with at least `--min-cells-per-type` cells (default 1) and `--min-type-fraction` of matched labeled cells (default 0). At least two types are required. The atlas size filters can be requested with `--min-cells-per-type 10 --min-type-fraction 0.01` on previously curated input. No dataset-specific annotation or confidence filtering is performed.

The default for cell input is **average first**, then normalize: compute each type's arithmetic mean, divide by its column sum, multiply by 10,000, and apply log1p (`--normalization log1p`). With `--normalization none` use the untransformed means. For template input the default is `none`; request `log1p` only if the supplied templates are unnormalized means.

### One result table, four levels

In **`identifiability.tsv`**, filter by `level` and `metric`, and read the number in `value`. Blank identifiers are not applicable; `NA` in the value column means undefined. `celltype` and `celltype_b` identify a pair; `direction` identifies a singular direction. With cell-level input, `n_cells` counts the first type or all cells for sample-wide metrics; `n_cells_b` counts the second type.

| Level | Metrics | Interpretation |
|---|---|---|
| `global` | `I_min`, `I_cond`, `I_gm` | Minimum singular value, spectral condition number and geometric mean across K type directions. For numerical rank < K: 0, infinity and 0. |
| `directional` | `singular_value`, `loading`, `weakest_share` | Descending spectrum and signed right singular vector entries, oriented so the largest absolute entry is positive. `is_weakest` marks minimum directions. The share for each type sums squared loadings across those directions. |
| `pairwise` | `H`, `H_squared` | Two rows per unordered pair. For each positive-mass B column, add 1e−12 per feature and normalize to sum 1. H is the Euclidean distance between square-root profiles divided by √2. Smaller H means more similar profiles. |
| `single_type` | `I_type`, `residual_norm`, `column_norm` | Project a template onto the span of the others. I_type is the residual norm divided by the template norm. A zero template yields NA for I_type and its pairwise distances. |

Supporting files: `templates.tsv` is the actual feature × type input B used for the scores (reusable via `--templates`); `cells.csv` records retained cells and labels for cell-level input only. `settings.json` records source files, filters, dimensions, numerical rank and tolerance; `manifest.json` is the reuse key.

The only plots are **Fig. 2d** (`fig2d_loadings.png`: absolute loadings with singular values above) and **Fig. 2e** (`fig2e_hellinger.png`: strict lower triangle of **H**, not H²). The H scale spans the observed finite pairwise distances in that sample, excluding the diagonal. For a constant distance the scale expands slightly; all missing pairs produce NA without a colorbar. No red highlights. PNGs are 300 dpi in `figures_png/`. `--formats png,pdf` saves PNGs and editable vector PDFs in `figures_png_pdf/`. `--no-plots` computes tables only. To redraw, point `minimvi plot --tables` at a directory containing just `identifiability.tsv`. Previous versions lack directional loadings; recompute from expression or B.

## Configuration reference

Unspecified keys use these defaults. All method settings are JSON keys; use a new output directory for an altered configuration. Full-cell fitting and the Poisson graph are the only supported methods in this release.

| Key | Default | Meaning |
|---|---|---|
| `input_root`, `meta_root`, `output_dir` | required | Parent of sample matrix folders, metadata folder, and a separate output folder. |
| `samples` | discover all | Optional list of exact folder names; CLI `--samples NAME ...` takes precedence. |
| `label_column` | `Subtype` | Metadata column of known cell types; change to e.g. `celltype`. |
| `min_genes_per_cell` | 0 | Minimum number of detected **gene** features per cell before type filtering. |
| `min_cells_per_type` | 30 | Minimum labeled cells to retain a type in that sample after cell QC. |
| `hvg_min_cells`, `hvg_n_top` | 10, 2000 | Minimum cells detecting a feature and requested number of HVGs **per view**. Insufficient candidates or a failed LOESS fit are errors. |
| `graph_k`, `graph_pcs`, `graph_seed` | 12, 30, 0 | Hyperedge size including center, maximum PCs per view, graph PCA seed (full SVD is deterministic). |
| `latent_dim`, `epochs`, `seed` | 32, 1000, 42 | Encoder dimension, final epoch index (paper runner updates from 0 through this index), and training/clustering seed. |
| `consistency_weight`, `consistency_warmup` | 0.3, 10 | Instance consistency weight and first epoch using it. |
| `device`, `threads`, `save_models` | `auto`, 8, false | Auto-select CUDA if available, otherwise CPU; CPU thread budget; optionally persist `model.pt`. |
| `n_clusters`, `kmeans_n_init` | `reference`, 50 | Reference type count or an explicit integer ≥2 and less than cell count; K-means restarts. |
| `pca_baselines`, `baseline_pcs` | true, null | Include the four PCA baselines; null matches latent dimension (capped by data dimensions). |

Other fixed architecture choices: 600- and 200-unit view layers, 10-unit interaction heads, a 512-unit decoder hidden layer and 0.5 view dropout. Reconstruction learning rates: 0.0005 (views) and 0.001 (fusion); separate consistency learning rate: 0.0001. Hyperedge aggregation is unweighted mean in both directions.

Completed stages are reused per sample only when the configuration and the input paths, sizes and modification times match. This is a fast provenance check, not a content checksum. Do not launch two jobs in the same sample/output directory. Per-sample `settings.json` records paths and settings. For CPU runs the exact PCA/SVD and exact neighbor search can be expensive; budget memory for dense HVG matrices. The tiny example validates operation, not equivalence to a published 16-sample score. Platform, library versions, and random initialization can affect results.

## Source layout

- `minimvi/data.py`: alignment, QC and HVGs.
- `minimvi/graph.py`: input condition weights, Poisson correction and kNN.
- `minimvi/model.py`: shared-hypergraph encoders and VCDN fusion/training.
- `minimvi/scores.py`: clustering evaluation.
- `minimvi/identifiability.py`: single-matrix scores and combined table; `minimvi/plots.py`: two heatmaps.
- `examples/`: tiny ready-to-run count matrices, generator, and mouse reproduction config.

The view-interaction module follows the MOGONET VCDN construction. The repository's upstream MIT notice is retained in [LICENSE](LICENSE). No third-party read quantifiers or annotation pipelines are bundled.

Run the core checks with `python -m unittest discover -s tests`. To exercise the complete CPU workflow on fresh output, run `minimvi run --config examples/demo.json --output-dir results/smoke`.
