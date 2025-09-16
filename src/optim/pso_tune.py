import argparse, json, copy, time
import numpy as np, yaml
import torch
from pathlib import Path
from ..utils.io import load_yaml, ensure_parent
from ..optim.pso import micro_pso
from ..training.train_honn import train_one, select_device, set_seeds


def load_data(data_yaml):
    npz = np.load(load_yaml(data_yaml)["paths"]["features_npz"], allow_pickle=True)
    return npz["X"], npz["Y"], npz["dates"]


def load_configs(data_yaml, feat_yaml, model_yaml, pso_yaml):
    return (
        load_yaml(data_yaml),
        load_yaml(feat_yaml),
        load_yaml(model_yaml),
        load_yaml(pso_yaml),
    )


def objective_factory(X, Y, dates, base_cfg, cov_target, cov_lambda):
    """
    Returns a function: params -> (score, aux)
    We override model hyperparams from params, shrink epochs for speed.
    """
    device = select_device(base_cfg.get("device", "auto"))
    seed = int(base_cfg.get("seed", 42))

    def obj(params):
        cfg = copy.deepcopy(base_cfg)
        # override model hyperparams
        for k, v in params.items():
            cfg["model"][k] = (
                float(v) if k in {"dropout", "lr", "weight_decay"} else int(v)
            )

        # short training for search
        cfg["model"]["epochs"] = max(80, int(base_cfg["model"].get("epochs", 400) // 4))
        cfg["model"]["patience"] = max(
            8, int(base_cfg["model"].get("patience", 20) // 2)
        )
        cfg["model"]["mc_dropout_T"] = 30

        set_seeds(seed)
        # train_one returns list of fold metrics; aggregate MAE, coverage
        results, _preds, _states = train_one(X, Y, dates, cfg, device)
        mae_vals = [r["MAE"] for r in results]
        cov_vals = [r.get("Coverage90", 0.0) for r in results]
        mae_mean = float(np.mean(mae_vals))
        cov_mean = float(np.mean(cov_vals))
        penalty = max(0.0, cov_target - cov_mean)
        score = mae_mean + cov_lambda * penalty
        aux = {"mae": mae_mean, "coverage": cov_mean}
        return score, aux

    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pso", required=True)
    args = ap.parse_args()

    data_cfg, feat_cfg, model_cfg, pso_cfg = load_configs(
        args.data, args.feat, args.model, args.pso
    )
    X, Y, dates = load_data(args.data)

    bounds = pso_cfg["bounds"]
    int_keys = [
        k for k in bounds.keys() if k in {"hidden1", "hidden2"}
    ]  # ints only these
    objective = objective_factory(
        X,
        Y,
        dates,
        model_cfg,
        cov_target=float(pso_cfg["objective"]["coverage_target"]),
        cov_lambda=float(pso_cfg["objective"]["coverage_lambda_scale"]),
    )

    start = time.time()
    best_params, best_score = micro_pso(
        objective_fn=objective,
        bounds=bounds,
        iters=int(pso_cfg.get("iterations", 12)),
        swarm_size=int(pso_cfg.get("swarm_size", 16)),
        seed=int(model_cfg.get("seed", 42)),
        int_keys=int_keys,
    )
    elapsed = time.time() - start

    # Update model config with best params
    tuned_cfg = copy.deepcopy(model_cfg)
    for k, v in best_params.items():
        tuned_cfg["model"][k] = (
            float(v) if k in {"dropout", "lr", "weight_decay"} else int(v)
        )

    # Persist tuned config next to original and also overwrite live model.yaml
    ensure_parent("artifacts/configs/model.tuned.yaml")
    with open("artifacts/configs/model.tuned.yaml", "w") as f:
        yaml.safe_dump(tuned_cfg, f)
    with open("configs/model.yaml", "w") as f:
        yaml.safe_dump(tuned_cfg, f)

    ensure_parent("artifacts/logs/pso_best.json")
    with open("artifacts/logs/pso_best.json", "w") as f:
        json.dump(
            {
                "best_params": best_params,
                "best_score": best_score,
                "elapsed_sec": elapsed,
            },
            f,
            indent=2,
        )

    print("[PSO] Best params:", best_params)
    print(
        f"[PSO] Score: {best_score:.4f} (lower is better). Tuned config written to configs/model.yaml."
    )


if __name__ == "__main__":
    main()
