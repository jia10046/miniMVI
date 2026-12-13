# Mouse_HIPP: input formats and examples

[Command-line parameters](../README.md#command-line-parameters) · [JSON parameters](../README.md#json-parameters) · [Mouse_HIPP.json](Mouse_HIPP.json)

## Identifiability

Choose one input mode:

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

Each view contains `matrix.mtx.gz` (raw counts, features × cells), `features.tsv` and `barcodes.tsv` (no header; IDs in column 1 in matrix order). All three files accept plain or gzip encoding.

```bash
minimvi run --config examples/Mouse_HIPP.json
```

**Output:** `results/Mouse_HIPP/train/encoder_latent_all.npy` (11,278 cells × 32 dimensions).

## Installation check

```bash
python check_installation.py --device cpu
```

| Parameter | Default | Description |
|---|---|---|
| `--device` | `cuda` | Run the short Mouse_HIPP test on `cpu` or `cuda` |
| `--output-root` | `results/installation_checks/` | Parent directory for test results |
