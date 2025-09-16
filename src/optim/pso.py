import numpy as np
from dataclasses import dataclass

@dataclass
class PSOConfig:
    swarm_size: int = 16
    iterations: int = 15
    w: float = 0.6
    c1: float = 1.4
    c2: float = 1.4

def micro_pso(objective_fn, bounds, iters=15, swarm_size=16, seed=42, int_keys=None):
    # bounds: dict name -> (low, high); ints only for keys in int_keys
    # objective_fn(params) -> (score, aux)
    rng = np.random.default_rng(seed)
    keys = list(bounds.keys())
    lo = np.array([bounds[k][0] for k in keys], dtype=float)
    hi = np.array([bounds[k][1] for k in keys], dtype=float)
    X = rng.uniform(lo, hi, size=(swarm_size, len(keys)))
    V = np.zeros_like(X)
    # Personal & global bests
    P = X.copy()
    P_scores = np.full((swarm_size,), np.inf)
    G = None
    G_score = np.inf

    def decode(vec):
        params = {}
        for i, k in enumerate(keys):
            v = vec[i]
            if int_keys and k in int_keys:
                v = int(round(v))
            params[k] = v
        return params

    for it in range(iters):
        for i in range(swarm_size):
            params = decode(X[i])
            score, _ = objective_fn(params)
            if score < P_scores[i]:
                P_scores[i] = score
                P[i] = X[i].copy()
            if score < G_score:
                G_score = score
                G = X[i].copy()
        # update velocities
        w, c1, c2 = 0.6, 1.4, 1.4
        r1 = rng.random(size=X.shape)
        r2 = rng.random(size=X.shape)
        V = w*V + c1*r1*(P - X) + c2*r2*(G - X)
        X = X + V
        X = np.clip(X, lo, hi)
    best_params = decode(G)
    return best_params, G_score
