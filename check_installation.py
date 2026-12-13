"""Check a miniMVI installation on Mouse_HIPP with a short training run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise SystemExit("[FAIL] " + reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda",
                        help="Device for the sparse propagation check and Mouse_HIPP (default cuda)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "installation_checks",
                        help="A fresh subdirectory is created for every test")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    print("[Python]", sys.executable, sys.version.split()[0], flush=True)
    import numpy as np
    import pandas as pd
    import scanpy
    import torch
    from skmisc.loess import loess  # Import the compiled extension, not just skmisc.
    from minimvi.cli import main as minimvi
    from minimvi.model import mean_propagator

    print(f"[ENV] numpy={np.__version__} scanpy={scanpy.__version__} "
          f"torch={torch.__version__} torch_cuda={torch.version.cuda}", flush=True)
    if args.device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable. Check nvidia-smi, environment and CUDA_VISIBLE_DEVICES.")
        print("[GPU]", torch.cuda.get_device_name(0), flush=True)
    torch.set_num_threads(2)
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    propagate = mean_propagator(edges, 3, args.device)
    x = torch.ones(3, 2, device=args.device, requires_grad=True)
    y = propagate(x)
    y.sum().backward()
    require(torch.allclose(y, x) and torch.allclose(x.grad, torch.ones_like(x)),
            "Sparse propagation or gradient check failed")
    print("[OK] sparse forward/backward:", args.device, flush=True)
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                   check=True, cwd=ROOT)

    folder = args.output_root.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix=args.device + "_", dir=folder))
    print("[TEST OUTPUT]", out, flush=True)
    example = ROOT / "examples" / "Mouse_HIPP.json"
    cfg = json.loads(example.read_text(encoding="utf8"))
    for key in ("input_root", "meta_root"):
        cfg[key] = str((example.parent / cfg[key]).resolve())
    # Check the whole path quickly without producing benchmark results.
    cfg.update(device=args.device, output_dir=str(out), epochs=1,
               hvg_n_top=256, kmeans_n_init=2, threads=2)
    config = out / "test_config.json"
    config.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    sample = out / cfg["samples"][0]

    minimvi(["identifiability", "--config", str(config), "--view", "gene",
             "--min-cells-per-type", "30", "--formats", "png,pdf"])
    ident = sample / "identifiability_gene"
    table = pd.read_csv(ident / "identifiability.tsv", sep="\t")
    require(set(table.level) == {"global", "directional", "pairwise", "single_type"},
            "Missing identifiability level")
    require((table.metric == "H").sum() == 136 and (table.metric == "I_type").sum() == 17,
            "Expected 17 types and 136 distinct pairs")
    for name in ("fig2d_loadings", "fig2e_hellinger"):
        for ext in ("png", "pdf"):
            path = ident / "figures_png_pdf" / f"{name}.{ext}"
            require(path.is_file() and path.stat().st_size > 0, f"Missing {path}")
    print("[OK] identifiability: 4 levels, 136 pairs, PNG + PDF", flush=True)

    minimvi(["run", "--config", str(config)])
    weights = pd.read_csv(sample / "weights" / "weights.tsv", sep="\t")
    graph = np.load(sample / "graph" / "centered_edges.npy")
    z = np.load(sample / "train" / "encoder_latent_all.npy")
    scores = pd.read_csv(sample / "evaluate" / "clustering_metrics.tsv", sep="\t")
    require(len(weights) == 3 and (weights.weight > 0).all() and np.isclose(weights.weight.sum(), 3),
            "Expected three positive weights summing to 3")
    require(graph.shape == (11278, 12) and np.array_equal(graph[:, 0], np.arange(11278)),
            "Unexpected graph or center indices")
    require(z.shape == (11278, 32) and np.isfinite(z).all(), "Invalid latent array")
    require(set(scores.method) == {"miniMVI", "gene_PCA", "exon_PCA", "isoform_PCA", "concat_PCA"}
            and np.isfinite(scores[["ARI", "NMI", "AMI", "Completeness", "FMI"]]).all().all(),
            "Missing or non-finite clustering metrics")
    print(scores.to_string(index=False))
    print(f"[PASS] miniMVI device={args.device} cells=11278 K=12 latent=32 results={out}", flush=True)


if __name__ == "__main__":
    main()
