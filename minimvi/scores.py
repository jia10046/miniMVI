"""Post-fit clustering scores."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn import metrics

from .data import VIEWS
from .identifiability import template_scores  # Backwards-compatible import.


def evaluate(prepared, trained, cfg, out):
    cells = pd.read_csv(prepared/"cells.csv", dtype=str, keep_default_na=False)
    truth = cells.celltype.to_numpy()
    k = len(np.unique(truth)) if cfg["n_clusters"] == "reference" else cfg["n_clusters"]
    z = np.load(trained/"encoder_latent_all.npy")
    if not 2 <= k < len(z):
        raise ValueError("Expected 2 <= n_clusters < n_cells")
    assignments, rows = cells.copy(), []
    def score(name, x):
        y = KMeans(n_clusters=k, n_init=cfg["kmeans_n_init"], random_state=cfg["seed"]).fit_predict(x)
        assignments[name] = y
        rows.append(dict(method=name, feature_dim=x.shape[1], n_cells=len(y), target_K=k,
                         predicted_K=len(np.unique(y)), ARI=metrics.adjusted_rand_score(truth,y),
                         NMI=metrics.normalized_mutual_info_score(truth,y),
                         AMI=metrics.adjusted_mutual_info_score(truth,y),
                         Completeness=metrics.completeness_score(truth,y),
                         FMI=metrics.fowlkes_mallows_score(truth,y)))
    score("miniMVI",z)
    if cfg["pca_baselines"]:
        xs = [np.load(prepared/f"{v}_log.npy").astype(np.float32) for v in VIEWS]
        for name, x in zip((*VIEWS,"concat"), [*xs,np.concatenate(xs,axis=1)]):
            pc = min(cfg["baseline_pcs"] or z.shape[1],x.shape[0]-1,x.shape[1])
            score(name+"_PCA", PCA(pc,svd_solver="randomized",random_state=cfg["seed"]).fit_transform(x))
    assignments.to_csv(out/"clustering_assignments.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"clustering_metrics.tsv",sep="\t",index=False)
