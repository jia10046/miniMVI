"""Figure 2d and 2e panels drawn only from saved identifiability tables."""
import numpy as np
import pandas as pd


def distance_limits(h):
    """Ignore the masked triangle and missing pairs; keep constant panels valid."""
    x = h[np.isfinite(h)]
    if not x.size:
        return None
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return max(0., lo - .005), min(1., hi + .005)
    return lo, hi


def read_panels(tables):
    result = pd.read_csv(tables / "identifiability.tsv", sep="\t", dtype=str,
                         keep_default_na=False)
    singular = result[result.metric == "singular_value"]
    directions = singular.direction.tolist()
    labels = result.loc[result.metric == "I_type", "celltype"].tolist()
    k = len(labels)
    sv = singular.value.to_numpy(float)
    loadings = result[result.metric == "loading"]
    vectors = loadings.pivot(index="celltype", columns="direction", values="value")
    v = vectors.loc[labels, directions].to_numpy(float)
    pairs = result[result.metric == "H"]
    if (k < 2 or v.shape != (k, k) or len(set(labels)) != k or len(set(directions)) != k
            or len(pairs) != k*(k-1)//2 or not np.isfinite(v).all()):
        raise ValueError("Incompatible type labels, singular directions or pair table")
    index = {s: i for i, s in enumerate(labels)}
    h = np.full((k-1, k-1), np.nan)
    seen = set()
    for row in pairs.itertuples():
        j, i = sorted((index[row.celltype], index[row.celltype_b]))
        if i == j or (i, j) in seen:
            raise ValueError("Duplicate or self pair")
        seen.add((i, j))
        if row.value != "NA":
            h[i-1, j] = float(row.value)
    return labels, directions, sv, v, h


def plot(tables, out, formats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, directions, sv, v, h = read_panels(tables)
    k = len(labels)

    def save(fig, name):
        try:
            for fmt in formats:
                fig.savefig(out / f"{name}.{fmt}", dpi=300, bbox_inches="tight", pad_inches=.08)
        finally:
            plt.close(fig)

    def axes(fig, left, bottom, width, height):
        w, h = fig.get_size_inches()
        ax = fig.add_axes([left / w, bottom / h, width / w, height / h])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=3)
        return ax

    def heatmap(fig, values, x, y, width, cmap, limits, title):
        n = len(x)
        ax = axes(fig, .5, .5, width, width)
        lo, hi = limits if limits is not None else (0., 1.)
        mesh = ax.pcolormesh(np.ma.masked_invalid(values), cmap=cmap, vmin=lo, vmax=hi,
                             edgecolors="white", linewidth=.45, rasterized=False)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(n)+.5)
        ax.set_xticklabels(x, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(np.arange(n)+.5)
        ax.set_yticklabels(y)
        if limits is None:
            return ax, mesh
        cax = axes(fig, width+.71, .5+width*.09, .11, width*.82)
        bar = fig.colorbar(mesh, cax=cax, label=title)
        bar.outline.set_visible(False)
        bar.solids.set_rasterized(False)
        return ax, mesh

    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "pdf.fonttype": 42, "text.usetex": False,
                         **({"text.parse_math": False} if "text.parse_math" in matplotlib.rcParams else {}),
                         "axes.grid": False}):
        width = max(1.9, .245*k)
        fig = plt.figure(figsize=(width+1.5, width+2))
        heatmap(fig, np.abs(v), directions, labels, width, "Reds", (0., 1.), "Absolute loading |v|")
        bars = axes(fig, .5, width+.54, width, .85)
        bars.bar(np.arange(k)+.5, sv, width=.78, color="#5c87bd")
        bars.set(xlim=(0,k), ylim=(0,max(sv.max(), 1e-30)*1.08), xticks=[], yticks=[])
        for j, value in enumerate(sv):
            text = f"{value:.2f}" if .01 <= value < 10000 else f"{value:.2g}"
            bars.text(j+.5, 1.04, text, rotation=90, va="bottom", ha="center",
                      transform=bars.get_xaxis_transform())
        save(fig, "fig2d_loadings")

        width = max(1.95, (k-1)*.405)
        fig = plt.figure(figsize=(width+1.5, width+1))
        ax, mesh = heatmap(fig, h, labels[:-1], labels[1:], width,
                           "coolwarm", distance_limits(h), "Hellinger distance H")
        for i, j in zip(*np.tril_indices(k-1)):
            val = h[i, j]
            if not np.isfinite(val):
                ax.text(j+.5, i+.5, "NA", ha="center", va="center", color="#686868")
                continue
            rgb = mesh.cmap(mesh.norm(val))[:3]
            ink = "white" if np.dot(rgb, [.2126, .7152, .0722]) < .5 else "#181818"
            ax.text(j+.5, i+.5, f"{val:.3f}", ha="center", va="center", color=ink)
        save(fig, "fig2e_hellinger")
