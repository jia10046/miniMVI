"""Public CLI: staged, restartable per-sample analysis with explicit provenance."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits
from .data import VIEWS, file_at, prepare
from .graph import weights, graph
from .scores import evaluate

DEFAULT = dict(label_column="Subtype",min_genes_per_cell=0,min_cells_per_type=30,hvg_min_cells=10,
               hvg_n_top=2000,graph_k=12,graph_pcs=30,graph_seed=0,latent_dim=32,epochs=1000,
               seed=42,consistency_weight=.3,consistency_warmup=10,device="auto",threads=8,
               kmeans_n_init=50,n_clusters="reference",pca_baselines=True,baseline_pcs=None,
               save_models=False)
STAGES=("prepare","weights","graph","train","evaluate")


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def execute(root,name,key,fn):
    dest=root/name
    if dest.exists():
        if not (dest / "manifest.json").is_file():
            raise ValueError(f"{dest} exists without a manifest; choose a new directory.")
        if json.loads((dest/"manifest.json").read_text(encoding="utf8"))["key"]!=key:
            raise ValueError(f"Different inputs/settings for {dest}. Use a new output directory.")
        print(f"[reuse] {dest}",flush=True)
        return
    print(f"[{name}] {root.name}",flush=True)
    with TemporaryDirectory(dir=root,prefix=".stage_") as tmp:
        work=Path(tmp)/name
        work.mkdir()
        fn(work)
        (work/"manifest.json").write_text(json.dumps({"key":key}),encoding="utf8")
        work.rename(dest)


def run_sample(sample, c, a, paths):
    if not sample or Path(sample).name!=sample or sample in {".",".."}:
        raise ValueError(f"Invalid sample name: {sample}")
    views={v:paths["input_root"]/sample/"SC_output"/v for v in VIEWS}
    meta=paths["meta_root"]/(sample+"_meta.csv")
    inputs=[meta]+[file_at(d,f) for d in views.values() for f in ("matrix.mtx","barcodes.tsv","features.tsv")]
    source=[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in inputs]
    root=paths["output_dir"]/sample
    root.mkdir(parents=True,exist_ok=True)
    # Unchanged integration schema: allow reuse of v0.1 training artifacts.
    key=digest(dict(version="0.1.0",config=c,source=source))
    config_file=root/"settings.json"
    if config_file.exists():
        previous=json.loads(config_file.read_text(encoding="utf8"))
        if digest(dict(version="0.1.0",config=previous["settings"],source=previous["inputs"]))!=key:
            raise ValueError(f"{root} has incompatible inputs/settings; use a new output directory.")
    d=lambda stage: root/stage
    def need(stage):
        path=d(stage)/"manifest.json"
        if not path.exists() or json.loads(path.read_text())["key"]!=key:
            raise ValueError(f"Missing/incompatible {stage} for {sample}; run its prerequisite first (or use run).")
        return d(stage)
    def fit(out):
        from .model import train
        train(need("prepare"),need("weights"),need("graph"),c,out)
    jobs={
        "prepare":("prepare",lambda out: prepare(views,meta,c,out)),
        "weights":("weights",lambda out: weights(need("prepare"),out)),
        "graph":("graph",lambda out: graph(need("prepare"),c,out)),
        "train":("train",fit),
        "evaluate":("evaluate",lambda out:evaluate(need("prepare"),need("train"),c,out)),
    }
    for stage in STAGES if a.stage=="run" else (a.stage,):
        name,fn=jobs[stage]
        execute(root,name,key,fn)
    if not config_file.exists():
        config_file.write_text(json.dumps(dict(sample=sample,inputs=source,settings=c),indent=2),encoding="utf8")


def figure_options(parser):
    parser.add_argument("--formats", default="png", choices=("png", "png,pdf"),
                        help="PNG only (default) or PNG plus editable vector PDF")


def draw(tables, formats):
    from .plots import plot
    formats = formats.split(",")
    table = tables / "identifiability.tsv"
    if not table.is_file():
        raise ValueError(f"Missing {table}; run minimvi identifiability first")
    key = digest(["fig2-auto-v2", formats, hashlib.sha256(table.read_bytes()).hexdigest()])
    execute(tables, "figures_" + "_".join(formats), key, lambda out: plot(tables, out, formats))


def run_identifiability(a, p):
    from .identifiability import identify, sources
    if a.min_cells_per_type < 1 or not 0 <= a.min_type_fraction <= 1:
        p.error("Require --min-cells-per-type >= 1 and --min-type-fraction in [0,1]")
    if a.no_plots and a.formats != "png":
        p.error("--formats cannot be combined with --no-plots")
    normalization = a.normalization or ("none" if a.templates else "log1p")

    def analyze(path, meta, dest, label):
        options = dict(input_kind="templates" if meta is None else "expression",
                       normalization=normalization, inputs=sources(path, meta))
        if meta is not None:
            options.update(label_column=label, min_cells_per_type=a.min_cells_per_type,
                           min_type_fraction=a.min_type_fraction)
        key = digest(["identifiability-long-v1", options])
        dest.parent.mkdir(parents=True, exist_ok=True)
        execute(dest.parent, dest.name, key, lambda out: identify(path, meta, options, out))
        if not a.no_plots:
            draw(dest, a.formats)
        print(f"[output] {dest}", flush=True)

    if a.config:
        if a.meta:
            p.error("--config reads annotations from meta_root; omit --meta")
        cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
        base = a.config.resolve().parent
        root = a.input_root or base / cfg["input_root"]
        meta = a.meta_root or base / cfg["meta_root"]
        output = a.output_dir.resolve() if a.output_dir else base / cfg["output_dir"]
        selected = a.samples or cfg.get("samples") or sorted(
            d.name for d in root.iterdir() if (d / "SC_output").is_dir())
        if not selected or not isinstance(selected, list):
            p.error("Expected a nonempty sample list")
        view = a.view or "gene"
        for sample in selected:
            if not sample or Path(sample).name != sample or sample in {".", ".."}:
                p.error(f"Invalid sample name: {sample}")
            analyze((root / sample / "SC_output" / view).resolve(),
                    (meta / (sample + "_meta.csv")).resolve(),
                    (output / sample / ("identifiability_" + view)).resolve(),
                    a.label_column or cfg.get("label_column", "Subtype"))
        return
    if a.samples or a.view or a.input_root or a.meta_root:
        p.error("--samples, --view, --input-root and --meta-root require --config")
    if not a.output_dir:
        p.error("Provide --output-dir for this analysis")
    if a.matrix and not a.meta:
        p.error("--matrix requires --meta")
    if a.templates and (a.meta or a.label_column or a.min_cells_per_type != 1 or a.min_type_fraction):
        p.error("--templates takes a features x types file, without cell-level options")
    path = (a.templates or a.matrix).resolve()
    if a.templates and not path.is_file():
        p.error(f"Expected a template CSV or TSV file: {path}")
    analyze(path, a.meta.resolve() if a.meta else None, a.output_dir.resolve(),
            a.label_column or "Subtype")


def main(argv=None):
    p = argparse.ArgumentParser(description="miniMVI | three-view integration or independent identifiability")
    commands = p.add_subparsers(dest="stage", required=True)
    ident = commands.add_parser("identifiability", help="Analyze one expression matrix or template B; no training")
    source = ident.add_mutually_exclusive_group(required=True)
    source.add_argument("--matrix", type=Path, help="Features x cells CSV/TSV or Matrix Market folder")
    source.add_argument("--templates", type=Path, help="Features x cell types CSV/TSV; used as supplied by default")
    source.add_argument("--config", type=Path, help="Use sample paths from an integration JSON (one view only)")
    ident.add_argument("--meta", type=Path, help="Annotation CSV/TSV; first column is the barcode")
    ident.add_argument("--label-column", help="Annotation column (default: Subtype or JSON label_column)")
    ident.add_argument("--output-dir", type=Path, help="New results directory; for --config, parent of sample folders")
    ident.add_argument("--input-root", type=Path, help="Override JSON matrix root")
    ident.add_argument("--meta-root", type=Path, help="Override JSON annotation root")
    ident.add_argument("--view", choices=VIEWS, help="With --config only; default gene")
    ident.add_argument("--samples", nargs="+", help="Sample folders to select with --config")
    ident.add_argument("--normalization", choices=("log1p", "none"),
                       help="Type means: scale to 10,000 then log1p (default for cells), or none (default for templates)")
    ident.add_argument("--min-cells-per-type", type=int, default=1, help="Minimum labeled cells per type (1)")
    ident.add_argument("--min-type-fraction", type=float, default=0., help="Minimum fraction of labeled cells (0)")
    ident.add_argument("--no-plots", action="store_true", help="Only calculate tables")
    figure_options(ident)
    render = commands.add_parser("plot", help="Redraw Figure 2d/e heatmaps from saved tables only")
    render.add_argument("--tables", type=Path, required=True, help="Folder containing identifiability.tsv")
    figure_options(render)
    for stage in ("run", *STAGES):
        cmd = commands.add_parser(stage, help="Full integration through clustering" if stage == "run"
                                  else "Integration stage: " + stage)
        cmd.add_argument("--config", type=Path, required=True, help="Integration JSON")
        cmd.add_argument("--samples", nargs="+", help="Run only these input sample folders")
        for k in ("input-root", "meta-root", "output-dir"):
            cmd.add_argument("--" + k, type=Path, help="Override config path (relative to current directory)")
    a = p.parse_args(argv)
    if a.stage == "plot":
        return draw(a.tables.resolve(), a.formats)
    if a.stage == "identifiability":
        with threadpool_limits(limits=4):
            return run_identifiability(a, ident)
    options=json.loads(a.config.read_text(encoding="utf-8-sig"))
    paths={}
    for k in ("input_root","meta_root","output_dir"):
        val=options.pop(k,None)
        override=getattr(a,k)
        if override is None and not val: p.error(f"Missing required path: {k}")
        paths[k]=override.resolve() if override is not None else (a.config.resolve().parent/Path(val)).resolve()
    selection=options.pop("samples",None)
    if set(options)-DEFAULT.keys():
        p.error("Unknown config keys: "+str(set(options)-DEFAULT.keys()))
    c={**DEFAULT,**options}
    for k in ("threads","min_cells_per_type","hvg_min_cells","hvg_n_top","graph_pcs","latent_dim","kmeans_n_init"):
        if type(c[k]) is not int or c[k]<1: p.error(f"{k} must be a positive integer")
    for k in ("seed","graph_seed","min_genes_per_cell","epochs","consistency_warmup","graph_k"):
        if type(c[k]) is not int or c[k] < (2 if k=="graph_k" else 0): p.error(f"Invalid {k}")
    for k in ("pca_baselines","save_models"):
        if type(c[k]) is not bool: p.error(f"{k} must be true or false")
    if c["n_clusters"]!="reference" and (type(c["n_clusters"]) is not int or c["n_clusters"]<2):
        p.error("n_clusters must be reference or an integer >= 2")
    if c["baseline_pcs"] is not None and (type(c["baseline_pcs"]) is not int or c["baseline_pcs"]<1):
        p.error("baseline_pcs must be null or a positive integer")
    import math
    if type(c["consistency_weight"]) not in (int,float) or not math.isfinite(c["consistency_weight"]) or c["consistency_weight"]<0:
        p.error("consistency_weight must be finite and nonnegative")
    selected=a.samples or selection or sorted(d.name for d in paths["input_root"].iterdir() if (d/"SC_output").is_dir())
    if not isinstance(selected,list) or not selected or len(selected)!=len(set(selected)):
        p.error("Expected nonempty unique sample list")
    with threadpool_limits(limits=c["threads"]):
        for sample in selected:
            run_sample(sample,c,a,paths)
    if a.stage in ("run","evaluate"):
        import pandas as pd
        rows=[pd.read_csv(paths["output_dir"]/s/"evaluate"/"clustering_metrics.tsv",sep="\t").assign(sample=s) for s in selected]
        frame=pd.concat(rows,ignore_index=True)
        # Subset invocations must not overwrite the full-cohort summary.
        suffix=digest(sorted(selected))[:10]
        folder=paths["output_dir"]
        frame.to_csv(folder/f"clustering_by_sample_{suffix}.tsv",sep="\t",index=False)
        frame.groupby("method")[["ARI","NMI","AMI","Completeness","FMI"]].mean().to_csv(
            folder/f"clustering_mean_{suffix}.tsv",sep="\t")
