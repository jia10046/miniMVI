"""Independent, single-matrix cell-type identifiability (Figures 2 and 3)."""
import json

import numpy as np
import pandas as pd
from scipy import sparse

from .data import file_at, ids, matrix

EPS = 1e-12


def _read(path):
    """Read the header as data so pandas cannot silently rename duplicate types."""
    sep = "\t" if path.name.lower().removesuffix(".gz").endswith(".tsv") else ","
    raw = pd.read_csv(path, sep=sep, header=None, dtype=str, keep_default_na=False,
                      encoding="utf-8-sig")
    names = pd.Index(raw.iloc[0, 1:])
    index = pd.Index(raw.iloc[1:, 0])
    for axis in (names, index):
        if axis.empty or not axis.is_unique or (axis.str.strip() == "").any():
            raise ValueError(f"{path}: row and column identifiers must be unique and nonempty")
    frame = raw.iloc[1:, 1:]
    frame.index, frame.columns = index, names
    return frame


def _nonnegative(x):
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected finite nonnegative expression values")


def read_expression(path):
    """Return feature IDs, barcode IDs and a cells by features matrix."""
    if path.is_dir():
        return ids(path, "features.tsv"), ids(path, "barcodes.tsv"), matrix(path)
    frame = _read(path)
    x = frame.to_numpy(dtype=float).T
    _nonnegative(x)
    return frame.index, frame.columns, x


def type_means(path, meta, label, minimum, fraction):
    features, barcodes, x = read_expression(path)
    ann = _read(meta)
    if label not in ann:
        raise ValueError(f"No '{label}' column in {meta}; available: {list(ann.columns)}")
    labels = ann[label].reindex(barcodes).fillna("").str.strip()
    labeled = labels.ne("")
    n = int(labeled.sum())
    counts = labels[labeled].value_counts()
    keep = counts[(counts >= minimum) & (counts >= fraction * n)]
    selected = labels.isin(keep.index).to_numpy()
    names, groups, sizes = np.unique(labels[selected].to_numpy(), return_inverse=True,
                                     return_counts=True)
    if len(names) < 2:
        raise ValueError(f"Need at least two retained types: {n} labeled / {len(labels)} "
                         "input cells. Check barcodes, label column and thresholds.")
    averaging = sparse.csr_matrix((1. / sizes[groups], (groups, np.flatnonzero(selected))),
                                  shape=(len(names), len(barcodes)))
    means = averaging @ x
    if sparse.issparse(means):
        means = means.toarray()
    cells = pd.DataFrame(dict(barcode=barcodes[selected], celltype=labels[selected].to_numpy()))
    audit = dict(n_input=len(labels), n_labeled=n, n_retained=len(cells),
                 n_missing_metadata=int((~barcodes.isin(ann.index)).sum()),
                 n_unused_metadata=int((~ann.index.isin(barcodes)).sum()))
    return pd.DataFrame(means.T, index=features, columns=names), cells, audit


def normalize_templates(b):
    """Apply target_sum=10,000 and log1p to type means, NOT individual cells."""
    totals = b.sum(axis=0)
    return np.log1p(1e4 * np.divide(b, totals, out=np.zeros_like(b, dtype=float),
                                    where=totals > 0))


def decompose(b):
    # QR avoids materializing a feature-by-feature matrix. Full V on the small
    # factor retains all K type directions even when there are fewer features.
    r = np.linalg.qr(b, mode="r")
    _, s, vt = np.linalg.svd(r, full_matrices=True)
    tol = s[0] * max(b.shape) * np.finfo(float).eps
    s = np.pad(s, (0, b.shape[1] - len(s)))
    s[s <= tol] = 0.
    v = vt.T
    dominant = v[np.argmax(np.abs(v), axis=0), np.arange(len(s))]
    v[:, dominant < 0] *= -1
    return r, s, v, tol


def _scores(b, names, nonnegative, r, s, v, tol, pseudocount):
    rank = int(np.count_nonzero(s))
    full = rank == len(names)
    weakest = (s - s[-1]) <= tol
    overall = dict(n_features=b.shape[0], n_types=len(names), rank=rank,
                   I_min=s[-1], I_cond=s[0]/s[-1] if full else np.inf,
                   I_gm=np.exp(np.log(s).mean()) if full else 0.,
                   weakest_multiplicity=int(weakest.sum()))
    single, pairs = [], []
    for i, name in enumerate(names):
        col = r[:, i]
        norm = np.linalg.norm(col)
        u, sj, _ = np.linalg.svd(np.delete(r, i, axis=1), full_matrices=False)
        basis = u[:, sj > tol]
        residual = np.linalg.norm(col - basis @ (basis.T @ col))
        single.append(dict(celltype=name, I_type=min(1., residual / norm) if norm else np.nan,
                           column_norm=norm, residual_norm=residual,
                           weakest_share=np.sum(v[i, weakest] ** 2)))
    if nonnegative:
        _nonnegative(b)
        mass = b.sum(axis=0)
        root = np.sqrt(np.divide(b + pseudocount, mass + b.shape[0] * pseudocount,
                                 out=np.zeros_like(b), where=mass > 0))
        for j in range(len(names)):
            for i in range(j):
                h2 = (np.clip(.5 * np.sum((root[:, i] - root[:, j]) ** 2), 0, 1)
                      if mass[i] > 0 and mass[j] > 0 else np.nan)
                pairs.append(dict(type_a=names[i], type_b=names[j], H=np.sqrt(h2), H_squared=h2))
    return overall, single, pairs


def template_scores(b, names, nonnegative=True, *, pseudocount=0.):
    """Low-level scores on the exact supplied B; retain the v0.1 Python API."""
    b = np.asarray(b, dtype=float)
    if not np.isfinite(b).all() or not np.isfinite(pseudocount) or pseudocount < 0:
        raise ValueError("Expected finite templates and a finite nonnegative pseudocount")
    if b.ndim != 2 or not b.shape[0] or b.shape[1] != len(names) or len(names) < 2:
        raise ValueError("Expected a nonempty features x types matrix and >=2 column names")
    return _scores(b, names, nonnegative, *decompose(b), pseudocount)


def sources(path, meta):
    if path.is_dir():
        paths = [file_at(path, name) for name in ("matrix.mtx", "features.tsv", "barcodes.tsv")]
    else:
        paths = [path]
    if meta is not None:
        paths.append(meta)
    return [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]


def results_table(overall, single, pairs, cells, s, v, tol):
    """One tidy table; the two figures can be reconstructed from this alone."""
    sizes = {} if cells is None else cells.celltype.value_counts().to_dict()
    rows = []

    def add(level, metric, value, a="", b="", direction="", weak=""):
        n = sum(sizes.values()) if sizes and not a else sizes.get(a, "")
        rows.append((level, metric, value, a, b, direction, weak, n, sizes.get(b, "")))

    for metric in ("I_min", "I_cond", "I_gm"):
        add("global", metric, overall[metric])
    for j, sigma in enumerate(s):
        direction = f"SV{j+1}"
        weak = bool(sigma - s[-1] <= tol)
        add("directional", "singular_value", sigma, direction=direction, weak=weak)
        for i, row in enumerate(single):
            add("directional", "loading", v[i, j], row["celltype"],
                direction=direction, weak=weak)
    for row in single:
        add("directional", "weakest_share", row["weakest_share"], row["celltype"])
    for pair in pairs:
        for metric in ("H", "H_squared"):
            add("pairwise", metric, pair[metric], pair["type_a"], pair["type_b"])
    for row in single:
        for metric in ("I_type", "residual_norm", "column_norm"):
            add("single_type", metric, row[metric], row["celltype"])
    return pd.DataFrame(rows, columns=["level", "metric", "value", "celltype", "celltype_b",
                                       "direction", "is_weakest", "n_cells", "n_cells_b"])


def identify(path, meta, options, out):
    """Write one set of tables. A precomputed template requires no metadata."""
    if meta is None:
        frame = _read(path)
        cells, audit = None, {}
    else:
        frame, cells, audit = type_means(path, meta, options["label_column"],
                                         options["min_cells_per_type"], options["min_type_fraction"])
    names = frame.columns.tolist()
    if len(names) < 2:
        raise ValueError("Need at least two type columns in the template")
    b = frame.to_numpy(dtype=float)
    _nonnegative(b)
    if options["normalization"] == "log1p":
        b = normalize_templates(b)
    r, s, v, tol = decompose(b)
    overall, single, pairs = _scores(b, names, True, r, s, v, tol, EPS)
    if cells is not None:
        cells.to_csv(out / "cells.csv", index=False)
    templates = pd.DataFrame(b, index=frame.index.rename("feature"), columns=names)
    templates.to_csv(out / "templates.tsv", sep="\t")
    result = results_table(overall, single, pairs, cells, s, v, tol)
    result.to_csv(out / "identifiability.tsv", sep="\t", index=False, na_rep="NA")
    settings = dict(**options, **audit, n_types=len(names), n_features=b.shape[0],
                    rank=overall["rank"], weakest_multiplicity=overall["weakest_multiplicity"],
                    rank_tolerance=float(tol), probability_pseudocount=EPS)
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    print(f"[identifiability] {b.shape[0]} features x {len(names)} types; "
          f"rank={overall['rank']}; normalization={options['normalization']}", flush=True)
