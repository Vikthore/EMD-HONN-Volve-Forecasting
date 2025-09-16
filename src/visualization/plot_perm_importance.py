import os, json, torch, numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from ..models.honn import HONN
from ..utils.io import load_yaml
from ..utils.time_splits import expanding_splits
from ..utils.metrics import mae

sns.set_theme(context="talk", style="whitegrid")
out_csv = Path("artifacts/reports/perm_importance.csv")
out_png = Path("artifacts/reports/perm_importance_top20.png")
out_csv.parent.mkdir(parents=True, exist_ok=True)

if not out_csv.exists():
    # compute on the fly (last fold)
    bundle = torch.load("artifacts/models/honn_best.pt", map_location="cpu")
    data_cfg = load_yaml("configs/data.yaml")
    npz = np.load(data_cfg["paths"]["features_npz"], allow_pickle=True)
    X, Y, dates = npz["X"], npz["Y"], npz["dates"]
    feat_names = npz.get("feature_names", None)
    names = (
        [f"f{i}" for i in range(X.shape[1])]
        if feat_names is None
        else list(map(str, feat_names))
    )

    last = None
    for sl in expanding_splits(
        len(dates),
        n_splits=bundle["config"]["splits"]["n_splits"],
        min_train_frac=bundle["config"]["splits"]["min_train_frac"],
    ):
        last = sl
    tr, va, te = last
    Xt, Yt = X[te], Y[te]
    Xt_n = (Xt - bundle["x_mu"]) / bundle["x_sd"]

    mcfg = bundle["config"]["model"]
    model = HONN(
        X.shape[1],
        Y.shape[1],
        hidden1=int(mcfg["hidden1"]),
        hidden2=int(mcfg["hidden2"]),
        dropout=float(mcfg["dropout"]),
        activation=mcfg.get("activation", "gelu"),
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    with torch.no_grad():
        base = model(torch.from_numpy(Xt_n)).numpy()
    base_mae = mae(Yt, base)

    K = min(50, Xt_n.shape[1])
    cols = list(range(K))
    rng = np.random.default_rng(42)
    deltas = []
    for j in cols:
        Xp = Xt_n.copy()
        rng.shuffle(Xp[:, j])
        with torch.no_grad():
            yp = model(torch.from_numpy(Xp)).numpy()
        deltas.append(mae(Yt, yp) - base_mae)

    pd.DataFrame(
        {"feature": [names[j] for j in cols], "delta_MAE": deltas}
    ).sort_values("delta_MAE", ascending=False).to_csv(out_csv, index=False)

# Plot
df = pd.read_csv(out_csv).sort_values("delta_MAE", ascending=False).head(20)
fig, ax = plt.subplots(figsize=(10, 7))
sns.barplot(data=df, y="feature", x="delta_MAE", ax=ax, orient="h")
ax.set(
    title="Permutation importance (ΔMAE on test, top-20)",
    xlabel="Increase in MAE when permuted",
    ylabel="",
)
fig.tight_layout()
fig.savefig(out_png, dpi=160)
print(f"Saved {out_png}")
