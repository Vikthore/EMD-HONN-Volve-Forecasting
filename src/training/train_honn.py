import argparse, json, csv, yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ..utils.io import load_yaml, ensure_parent
from ..utils.metrics import mae, rmse, smape, mape, coverage
from ..utils.time_splits import expanding_splits
from ..models.honn import HONN


# --------- utilities ----------
def select_device(spec: str):
    if spec == "cuda" or (spec == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def set_seeds(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def to_tensor(x, device):  # float32 always
    return torch.from_numpy(x.astype(np.float32)).to(device)


# --------- training one experiment ----------
def train_one(X, Y, dates, cfg, device):
    n_splits = int(cfg["splits"].get("n_splits", 3))
    min_train_frac = float(cfg["splits"].get("min_train_frac", 0.60))
    mcfg = cfg["model"]

    folds = []
    for tr, va, te in expanding_splits(len(dates), n_splits, min_train_frac):
        if va.start < va.stop and te.start < te.stop:
            folds.append((tr, va, te))
    assert folds, "No valid folds—check split settings."

    results, preds_all, states = [], [], []

    for fold_id, (tr, va, te) in enumerate(folds, 1):
        Xtr, Ytr = X[tr], Y[tr]
        Xva, Yva = X[va], Y[va]
        Xte, Yte = X[te], Y[te]

        # ---- Standardize by TRAIN ----
        x_mu = Xtr.mean(0, keepdims=True)
        x_sd = Xtr.std(0, keepdims=True) + 1e-8
        Xtr_n = (Xtr - x_mu) / x_sd
        Xva_n = (Xva - x_mu) / x_sd
        Xte_n = (Xte - x_mu) / x_sd

        y_mu = Ytr.mean(0, keepdims=True)
        y_sd = Ytr.std(0, keepdims=True) + 1e-8
        Ytr_n = (Ytr - y_mu) / y_sd
        Yva_n = (Yva - y_mu) / y_sd

        # ---- Model ----
        in_dim, out_dim = X.shape[1], Y.shape[1]
        model = HONN(
            in_dim=in_dim,
            out_dim=out_dim,
            hidden1=int(mcfg.get("hidden1", 256)),
            hidden2=int(mcfg.get("hidden2", 128)),
            dropout=float(mcfg.get("dropout", 0.10)),
            activation=mcfg.get("activation", "gelu"),
        ).to(device)

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(mcfg.get("lr", 5e-4)),
            weight_decay=float(mcfg.get("weight_decay", 1e-4)),
        )
        crit = (
            nn.HuberLoss(delta=1.0, reduction="mean")
            if mcfg.get("loss", "huber").lower() == "huber"
            else nn.MSELoss()
        )

        # Optional LR scheduler (on original-scale MAE)
        use_sched = bool(mcfg.get("lr_scheduler", False))
        if use_sched:
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="min", factor=0.5, patience=10, verbose=False
            )

        bs = int(mcfg.get("batch_size", 64))
        epochs = int(mcfg.get("epochs", 400))
        patience = int(mcfg.get("patience", 30))

        train_dl = DataLoader(
            TensorDataset(to_tensor(Xtr_n, device), to_tensor(Ytr_n, device)),
            batch_size=bs,
            shuffle=True,
        )

        best_val = np.inf
        best_state = None
        wait = 0

        # ---- Train loop (validate on ORIGINAL-scale MAE) ----
        for _ in range(epochs):
            model.train()
            for xb, yb in train_dl:
                opt.zero_grad()
                yh = model(xb)
                loss = crit(yh, yb)
                loss.backward()
                opt.step()

            # Validation (compute MAE in original units)
            model.eval()
            with torch.no_grad():
                yvh_z = model(to_tensor(Xva_n, device)).cpu().numpy()
            yvh = yvh_z * y_sd + y_mu  # denorm
            val_mae = mae(Yva, yvh)

            if use_sched:
                sched.step(val_mae)

            if val_mae < best_val - 1e-7:
                best_val = val_mae
                wait = 0
                best_state = {
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "x_mu": x_mu,
                    "x_sd": x_sd,
                    "y_mu": y_mu,
                    "y_sd": y_sd,
                }
            else:
                wait += 1
                if wait >= patience:
                    break

        assert best_state is not None, "No best state—unexpected."

        # ---- Test: deterministic mean (if mc_inference=False) + MC intervals ----
        model.load_state_dict(best_state["model"])

        use_mc_mean = bool(mcfg.get("mc_inference", False))
        T = int(mcfg.get("mc_dropout_T", 50))

        if use_mc_mean:
            # MC-mean for point forecast (previous behavior)
            model.train()  # enable dropout
            yhats = []
            with torch.no_grad():
                xt = to_tensor(Xte_n, device)
                for _ in range(T):
                    yhats.append(model(xt).cpu().numpy())
            yhats = np.stack(yhats, axis=0)
            ymean_z = yhats.mean(0)
            ylo_z = np.percentile(yhats, 5, axis=0)
            yhi_z = np.percentile(yhats, 95, axis=0)
        else:
            # Deterministic point forecast for metrics (dropout OFF)
            model.eval()
            with torch.no_grad():
                ydet_z = model(to_tensor(Xte_n, device)).cpu().numpy()
            # MC only for intervals
            model.train()
            yhats = []
            with torch.no_grad():
                xt = to_tensor(Xte_n, device)
                for _ in range(T):
                    yhats.append(model(xt).cpu().numpy())
            yhats = np.stack(yhats, axis=0)
            ymean_z = ydet_z
            ylo_z = np.percentile(yhats, 5, axis=0)
            yhi_z = np.percentile(yhats, 95, axis=0)

        # Denormalize
        ymean = ymean_z * best_state["y_sd"] + best_state["y_mu"]
        ylo = ylo_z * best_state["y_sd"] + best_state["y_mu"]
        yhi = yhi_z * best_state["y_sd"] + best_state["y_mu"]

        # Metrics on original scale
        metrics = {
            "fold": fold_id,
            "MAE": mae(Yte, ymean),
            "RMSE": rmse(Yte, ymean),
            "sMAPE": smape(Yte, ymean),
            "MAPE": mape(Yte, ymean),
            "Coverage90": coverage(Yte, ylo, yhi),
            "n_test": int(len(Xte)),
        }
        results.append(metrics)

        preds_all.append(
            {
                "fold": fold_id,
                "dates": dates[te].astype("datetime64[D]").astype(str).tolist(),
                "y_true": Yte.tolist(),
                "y_hat_mean": ymean.tolist(),
                "y_p05": ylo.tolist(),
                "y_p95": yhi.tolist(),
            }
        )

        states.append(best_state)

    return results, preds_all, states


# --------- main ----------
def main(args):
    data_cfg = load_yaml(args.data)
    model_cfg = load_yaml(args.model)

    # Device & seed
    device = select_device(model_cfg.get("device", "auto"))
    set_seeds(int(model_cfg.get("seed", 42)))

    # Load features
    npz = np.load(data_cfg["paths"]["features_npz"], allow_pickle=True)
    X, Y, dates = npz["X"], npz["Y"], npz["dates"]

    # Train & collect
    results, preds, states = train_one(X, Y, dates, model_cfg, device)

    # Write metrics
    ensure_parent("artifacts/reports/metrics_honn.csv")
    with open("artifacts/reports/metrics_honn.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    # Write last-fold forecast
    with open("artifacts/reports/forecast_last_fold_honn.json", "w") as f:
        json.dump(preds[-1], f, indent=2)

    # Save best fold weights + scalers
    best_idx = int(np.argmin([r["MAE"] for r in results]))
    best = states[best_idx]
    ensure_parent("artifacts/models/honn_best.pt")
    torch.save(
        {
            "state_dict": best["model"],
            "x_mu": best["x_mu"],
            "x_sd": best["x_sd"],
            "y_mu": best["y_mu"],
            "y_sd": best["y_sd"],
            "config": model_cfg,
        },
        "artifacts/models/honn_best.pt",
    )

    # Persist resolved config
    ensure_parent("artifacts/configs/model.yaml")
    with open("artifacts/configs/model.yaml", "w") as f:
        yaml.safe_dump(model_cfg, f)

    print("HONN training complete. Metrics → artifacts/reports/metrics_honn.csv")
    print(
        f"Saved best fold → artifacts/models/honn_best.pt "
        f"(fold={results[best_idx]['fold']}, MAE={results[best_idx]['MAE']:.3f})"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feat", required=True)   # kept for CLI symmetry
    ap.add_argument("--model", required=True)
    ap.add_argument("--pso", required=True)    # unused
    ap.add_argument("--eval", required=True)   # unused
    main(ap.parse_args())
