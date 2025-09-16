import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from ..utils.io import load_yaml
from ..utils.time_splits import expanding_splits

sns.set_context("talk")
sns.set_style("whitegrid")


def pretty(n):
    # oil_rate_lag10 -> oil_rate (lag 10)
    if "_lag" in n:
        base, lag = n.split("_lag")
        return f"{base} (lag {lag})"
    return n


def main(args):
    data_cfg = load_yaml(args.data)
    npz = np.load(data_cfg["paths"]["features_npz"], allow_pickle=True)
    X = npz["X"]
    names = npz["feature_names"].tolist()
    dates = pd.to_datetime(npz["dates"]).to_numpy()

    # ---- use TRAIN slice only (first split's train indices) ----
    n = len(dates)
    tr, va, te = next(
        iter(expanding_splits(n, n_splits=3, min_train_frac=args.train_frac))
    )
    Xtr = X[tr]
    df = pd.DataFrame(Xtr, columns=names)

    # drop constant/near-constant columns
    keep = df.std(axis=0) > 1e-8
    df = df.loc[:, keep]
    names_kept = df.columns.tolist()

    # ---- pick a compact subset (top-N by variance, but keep family diversity) ----
    # rank by variance
        # ---- pick a compact subset with family quotas ----
    var = df.var().sort_values(ascending=False)
    cand = list(var.index)

    def pick(prefix, k):
        return [c for c in cand if c.startswith(prefix)][:k]

    selected = []
    # quotas (tune as you like; total will be <= args.topn)
    quotas = [
        (lambda c: c.startswith("oil_rate_lag"),  min(14, args.topn//3)),
        (lambda c: c.startswith("water_rate_lag"), min(6, args.topn//6)),
        (lambda c: c.startswith("gas_rate_lag"),   min(6, args.topn//6)),
        (lambda c: (c.startswith("IMF") or c.startswith("RESIDUAL")), min(6, args.topn//6)),
        (lambda c: ("_roll" in c or "_std" in c),  min(6, args.topn//6)),
        (lambda c: c in ("gor","wc","uptime"),     3),
    ]

    used = set()
    for pred, k in quotas:
        pool = [c for c in cand if pred(c) and c not in used]
        selected.extend(pool[:k])
        used.update(pool[:k])

    # fill remaining slots by overall variance
    for c in cand:
        if len(selected) >= args.topn: break
        if c not in used:
            selected.append(c); used.add(c)

    selected = selected[:args.topn]
    df_sel = df[selected].copy()
    df_sel.columns = [pretty(c) for c in selected]

    # ---- Spearman correlation on train slice ----
    corr = df_sel.corr(method="spearman").clip(-1, 1)

    # ===== View 1: Clustered heatmap =====
    g = sns.clustermap(
        corr,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.0,
        figsize=(12, 10),
        method="average",
        metric="euclidean",
        cbar_kws={"label": "Spearman ρ"},
    )
    g.ax_heatmap.set_title(
        "Feature correlation (Spearman) — clustered, train slice", pad=16
    )
    g.ax_heatmap.tick_params(labelsize=9)
    g.savefig(
        "artifacts/reports/feature_corr_clustermap.png", dpi=200, bbox_inches="tight"
    )
    plt.close(g.fig)

    # ===== View 2: Triangle heatmap (no dendrogram, cleaner labels) =====
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(14, 10))
    hm = sns.heatmap(
        corr,
        mask=mask,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"label": "Spearman ρ"},
        ax=ax,
    )
    ax.set_title("Feature correlation (Spearman) — lower triangle, train slice", pad=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.savefig(
        "artifacts/reports/feature_corr_triangle.png", dpi=220, bbox_inches="tight"
    )
    plt.close(fig)

    # Optional: dump the matrix for audit
    corr.to_csv("artifacts/reports/feature_corr_matrix.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--topn", type=int, default=30)  # reduce clutter
    ap.add_argument("--train_frac", type=float, default=0.60)
    args = ap.parse_args()
    main(args)
