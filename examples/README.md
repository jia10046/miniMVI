# Mouse_HIPP: inputs and parameters

Run commands from the [project root](../README.md). [Mouse_HIPP.json](Mouse_HIPP.json) points to the included hippocampus sample. miniMVI reads the matrices directly.

## Identifiability

Choose **one** input mode. No training outputs are needed.

```bash
# One view from the example configuration
minimvi identifiability --config examples/Mouse_HIPP.json --view gene --min-cells-per-type 30

# One matrix and annotations, without a configuration
minimvi identifiability --matrix examples/Mouse_HIPP/SC_output/gene \
  --meta examples/Mouse_HIPP/Mouse_HIPP_meta.csv --label-column Subtype \
  --min-cells-per-type 30 --output-dir results/gene_only

# Existing templates, without cell annotations
minimvi identifiability --templates results/gene_only/templates.tsv --output-dir results/from_templates
```

| Option | Meaning |
|---|---|
| `--config`, `--view` | Read one view: `gene` (default), `exon` or `isoform`. Uses only sample paths and label settings from the JSON. |
| `--matrix`, `--meta` | Matrix Market folder or feature × barcode CSV/TSV, plus annotation CSV/TSV. |
| `--templates` | Feature × type CSV/TSV with at least two cell types. Omit cell-level options. |
| `--label-column` | Cell-type column; defaults to `Subtype` or JSON `label_column`. |
| `--min-cells-per-type`, `--min-type-fraction` | Minimum count (1) and fraction (0–1, default 0) of labeled cells per type. Independent of integration thresholds. |
| `--normalization` | `log1p` scales each type profile to 10,000 and log-transforms it (default for cell input); `none` keeps values unchanged (default for templates). |
| `--output-dir` | Required destination with `--matrix` or `--templates`. With `--config`, sets the parent of `<sample>/identifiability_<view>/`. |
| `--no-plots`, `--formats` | Tables only, or choose `png` (default) or `png,pdf`. |
| `plot --tables` | Read the directory containing `identifiability.tsv`; write loading and Hellinger heatmaps in `figures_png/` or `figures_png_pdf/`. |

Use finite, nonnegative values. Matrix and template tables need a header and feature IDs in column 1. Annotations need a header, barcodes in column 1 and a label column. IDs must be unique. The gene example with the 30-cell cutoff yields 17 types and 136 distinct pairs.

**Python:** for an in-memory template, `template_scores` takes the matrix as supplied. It returns a global dictionary and lists of single-type and pairwise records. `decompose` returns the QR factor, singular values, type loadings and rank tolerance.

```python
import pandas as pd
from minimvi.identifiability import template_scores, decompose

t = pd.read_csv("results/gene_only/templates.tsv", sep="\t", index_col=0)
B = t.to_numpy(dtype=float)
overall, single, pairs = template_scores(B, t.columns.tolist(), pseudocount=1e-12)
R, singular_values, loadings, tolerance = decompose(B)
```

`pseudocount` smooths Hellinger probabilities (Python default 0; CLI 1e-12). Set `nonnegative=False` for signed templates in Python to skip Hellinger distances.

## Integration

```text
examples/
├── Mouse_HIPP.json
└── Mouse_HIPP/
    ├── Mouse_HIPP_meta.csv
    └── SC_output/
        ├── gene/
        ├── exon/
        └── isoform/
```

Each view contains `matrix.mtx.gz` (raw counts, features × cells), `features.tsv` and `barcodes.tsv` (no header; IDs in column 1 in matrix order). All three files accept plain or gzip encoding. Only labeled barcodes common to all three views are retained before filtering. With the example settings, the final embedding has 11,278 rows and 32 columns.

```bash
minimvi run --config examples/Mouse_HIPP.json
```

For a new sample, copy the JSON and set `input_root` (parent of sample folders), `meta_root` (contains `<sample>_meta.csv`), `output_dir` and `samples` (list of folder names; omit to discover samples). JSON paths are relative to the JSON file. CLI overrides `--input-root`, `--meta-root`, `--output-dir` are relative to the working directory. `--samples` accepts space-separated names. Matching completed stages are reused; choose a new output directory when changing inputs or settings.

| JSON setting | Default | Meaning |
|---|---|---|
| `label_column` | `"Subtype"` | Annotation column with cell-type labels |
| `min_genes_per_cell`, `min_cells_per_type` | 0, 30 | Minimum detected genes per cell and retained cells per type |
| `hvg_min_cells`, `hvg_n_top` | 10, 2000 | Minimum cells detecting each feature and number selected per view |
| `graph_pcs`, `graph_k` | 30, 12 | Residual PCs per view and hyperedge size **including** the center |
| `graph_seed` | 0 | PCA seed (the full SVD solver is deterministic) |
| `latent_dim`, `epochs` | 32, 1000 | Embedding width and last training epoch (starts at 0) |
| `consistency_weight`, `consistency_warmup` | 0.3, 10 | Strength and first epoch of the cross-view consistency update |
| `seed`, `threads` | 42, 8 | Training and evaluation seed; CPU thread limit |
| `device`, `save_models` | `"auto"`, `false` | CUDA if available, otherwise CPU; optionally save `train/model.pt` |
| `n_clusters`, `kmeans_n_init` | `"reference"`, 50 | Number of retained types or a specified integer; K-means restarts |
| `pca_baselines`, `baseline_pcs` | `true`, `null` | Include per-view and concatenated PCA; use the embedding width unless overridden |

For an installation check, run `python check_installation.py --device cpu` or use `--device cuda` (default). It runs the tests and a short Mouse_HIPP analysis with 256 features per view. Each check writes to a separate folder under `results/installation_checks/` or `--output-root`.
