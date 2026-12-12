"""Make reproducible synthetic count matrices. Never overwrite an existing example."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io, sparse


def generate(root):
    if root.exists():
        raise FileExistsError(f"{root} already exists; choose a new directory.")
    rng = np.random.default_rng(2026)
    n, k = 144, 4
    groups = np.repeat(np.arange(k), n // k)
    ids = np.array([f"cell_{i:03d}" for i in range(n)])
    (root/"meta").mkdir(parents=True)
    pd.DataFrame({"barcode": ids, "Subtype": [f"type_{i+1}" for i in groups]}).to_csv(
        root/"meta"/"DemoMouse_meta.csv", index=False)
    for v,d in zip(("gene","exon","isoform"),(220,300,240)):
        folder = root/"matrices"/"DemoMouse"/"SC_output"/v
        folder.mkdir(parents=True)
        rates = np.tile(rng.lognormal(-1,.95,d),(k,1))
        for i in range(k):
            rates[i,20*i:20*(i+1)] *= 4
        x = rng.poisson(rates[groups]*rng.lognormal(0,.35,n)[:,None])
        order = rng.permutation(n)
        io.mmwrite(str(folder/"matrix.mtx"),sparse.coo_matrix(x[order].T),symmetry="general")
        (folder/"features.tsv").write_text("".join(f"{v}_{i:03d}\n" for i in range(d)),encoding="utf8")
        (folder/"barcodes.tsv").write_text("".join(b+"\n" for b in ids[order]),encoding="utf8")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"mouse_demo")
    generate(p.parse_args().out)
