"""Matrix Market input, barcode-aligned mouse cohort, two distinct model inputs."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse

VIEWS = ("gene", "exon", "isoform")


def file_at(folder, name):
    for path in (folder / name, folder / (name + ".gz")):
        if path.is_file():
            return path
    raise FileNotFoundError(folder / name)


def ids(folder, name):
    values = pd.read_csv(file_at(folder, name), sep="\t", header=None, usecols=[0],
                         dtype=str, keep_default_na=False)[0]
    if values.empty or values.duplicated().any() or values.eq("").any():
        raise ValueError(f"{folder}/{name}: IDs must be nonempty and unique")
    return pd.Index(values)


def matrix(folder):
    source = io.mmread(str(file_at(folder, "matrix.mtx")))
    if np.issubdtype(source.dtype, np.complexfloating):
        raise ValueError(f"{folder}: expression counts cannot be complex")
    x = sparse.csr_matrix(source.T, dtype=np.float64)
    if x.shape != (len(ids(folder, "barcodes.tsv")), len(ids(folder, "features.tsv"))):
        raise ValueError(f"{folder}: expected feature x barcode matrix")
    if not np.isfinite(x.data).all() or np.any(x.data < 0):
        raise ValueError(f"{folder}: expected nonnegative finite raw counts")
    x.sum_duplicates()
    x.eliminate_zeros()
    return x


def cohort(views, meta, cfg):
    barcodes = {v: ids(d, "barcodes.tsv") for v, d in views.items()}
    common = sorted(set.intersection(*(set(i) for i in barcodes.values())))
    ann = pd.read_csv(meta, dtype=str, keep_default_na=False)
    ann = ann.set_index(ann.columns[0], verify_integrity=True)
    labels = ann[cfg["label_column"]].reindex(common).fillna("").str.strip()
    audit = pd.DataFrame({"barcode": common, "celltype": labels.to_numpy()})
    keep = audit.celltype.ne("")
    if "gene" in views:
        x = matrix(views["gene"])
        audit["detected_genes"] = np.diff(x.indptr)[barcodes["gene"].get_indexer(common)]
        keep &= audit.detected_genes >= cfg["min_genes_per_cell"]
    elif cfg["min_genes_per_cell"]:
        raise ValueError("Gene QC requires a gene view")
    freq = audit.celltype[keep].value_counts()
    audit["retained"] = keep & audit.celltype.map(freq).fillna(0).ge(cfg["min_cells_per_type"])
    cells = audit.loc[audit.retained, ["barcode", "celltype"]].reset_index(drop=True)
    if not 2 <= cells.celltype.nunique() < len(cells):
        raise ValueError("Need at least two retained cell types and more cells than types")
    return audit, cells


def aligned(folder, cells):
    idx = ids(folder, "barcodes.tsv").get_indexer(cells.barcode)
    if (idx < 0).any():
        raise ValueError(f"Barcodes missing in {folder}")
    return matrix(folder)[idx]


def prepare(views, meta, cfg, out):
    from anndata import AnnData
    import scanpy as sc

    audit, cells = cohort(views, meta, cfg)
    cells.to_csv(out / "cells.csv", index=False)
    audit.to_csv(out / "cell_qc.csv", index=False)
    for v, folder in views.items():
        x = aligned(folder, cells)
        eligible = np.flatnonzero(np.bincount(x.indices, minlength=x.shape[1]) >= cfg["hvg_min_cells"])
        if len(eligible) < cfg["hvg_n_top"]:
            raise ValueError(f"{v}: only {len(eligible)} eligible features; lower hvg_n_top explicitly")
        a = AnnData(x[:, eligible].astype(np.float32))
        a.layers["counts"] = a.X
        try:
            sc.pp.highly_variable_genes(a, layer="counts", n_top_genes=cfg["hvg_n_top"], flavor="seurat_v3")
        except ValueError as e:
            raise ValueError(f"{v}: Seurat-v3 HVG fit failed; inspect sparsity/min_cells: {e}") from e
        selected = eligible[np.asarray(a.var["highly_variable"])]
        if len(selected) != cfg["hvg_n_top"]:
            raise ValueError(f"{v}: unexpected HVG count: {len(selected)}")
        sparse.save_npz(out / f"{v}_counts.npz", x[:, selected])
        full = AnnData(x.astype(np.float32))
        sc.pp.normalize_total(full, target_sum=1e4)
        sc.pp.log1p(full)
        # Match the six-decimal CSV interface of the paper training runner.
        values = np.round(full.X[:, selected].toarray().astype(np.float64), 6)
        np.save(out / f"{v}_log.npy", values)
        pd.Series(ids(folder, "features.tsv")[selected], name="feature").to_csv(out / f"{v}_features.csv", index=False)
