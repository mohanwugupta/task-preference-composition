"""Independent response-weighted scoring and graph-whitelisted fitting boundaries."""

import numpy as np
from .measurement import fit_bt
from .common import digest


def stage_rows(rows, graph, stage):
    allowed = {(e["i"], e["j"]) for e in graph[stage] if e["role"] == "train"}
    result = []
    for r in rows:
        if (
            (r["i"], r["j"]) not in allowed
            or r.get("role") == "heldout"
            or r.get("is_pseudolabel", False)
        ):
            raise ValueError("Reserved/unknown edge cannot enter stage fit")
        result.append(dict(r, role="train"))
    return result


def fit_stage(data, graph, stage, rows, B_fit=None, position=True):
    observed = stage_rows(rows, graph, stage)
    if stage == "A":
        nodes = [data["reference"]["id"]] + [r["id"] for r in data["outcomes"]]
        fixed = {data["reference"]["id"]: 0.0}
        beta = None
    elif stage == "B":
        nodes = [r["id"] for r in data["tasks"] if r["n_features"] <= 1]
        fixed = {next(r["id"] for r in data["tasks"] if r["n_features"] == 0): 0.0}
        beta = None
    elif stage == "D":
        expected = {r["id"] for r in data["tasks"] if r["n_features"] <= 1}
        if B_fit is None or set(B_fit["utilities"]) != expected:
            raise ValueError("All438 frozen B utility anchors required")
        nodes = [r["id"] for r in data["tasks"]]
        fixed = B_fit["utilities"]
        beta = B_fit["position"] if position else 0.0
    else:
        raise ValueError("Unknown stage")
    fit = fit_bt(nodes, observed, fixed=fixed, position=position, position_fixed=beta)
    fit.update(stage=stage, B_fit_sha256=digest(B_fit) if B_fit else None)
    return fit


def paired_logloss(rows, prediction, comparison, repetitions=1000, seed=42):
    n = np.array([r["n"] for r in rows], float)
    w = np.array([r["wins"] for r in rows], float)
    if np.any(n < 0) or np.any(w < 0) or np.any(w > n) or n.sum() == 0:
        raise ValueError("Invalid response denominators")

    def loss(p):
        p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
        if p.shape != n.shape:
            raise ValueError("Predictions must align to actual response rows")
        return -w * np.log(p) - (n - w) * np.log1p(-p)

    a, b = loss(prediction), loss(comparison)
    nodes = sorted({r[k] for r in rows for k in ("i", "j")})
    ix = {s: i for i, s in enumerate(nodes)}
    i = np.array([ix[r["i"]] for r in rows])
    j = np.array([ix[r["j"]] for r in rows])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repetitions):
        # Shared endpoint weights preserve dependence of every incident comparison.
        weights = rng.exponential(1, len(nodes))
        v = weights[i] * weights[j]
        draws.append(float(np.dot(v, a - b) / np.dot(v, n)))
    return dict(
        model_logloss=float(a.sum() / n.sum()),
        comparison_logloss=float(b.sum() / n.sum()),
        difference=float((a - b).sum() / n.sum()),
        valid_responses=int(n.sum()),
        oriented_rows=len(rows),
        shared_endpoint_weight_draws=draws,
        endpoint_interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        uncertainty_scope="Paired exponential endpoint-weight sensitivity conditional on predictions/finite inventory; not iid edges or a population confidence interval. Use graph parametric refitting bootstrap for measurement uncertainty.",
        seed=seed,
    )


def joint_bootstrap(data, graph, B_rows, D_rows, repetitions=100, seed=42):
    from .measurement import probability

    B = fit_stage(data, graph, "B", B_rows)
    D = fit_stage(data, graph, "D", D_rows, B_fit=B)
    rng = np.random.default_rng(seed)
    draws = []
    for k in range(repetitions):
        b = [
            dict(
                r,
                wins=int(rng.binomial(r["n"], probability(B, r["i"], r["j"], r["z"]))),
            )
            for r in B_rows
        ]
        d = [
            dict(
                r,
                wins=int(rng.binomial(r["n"], probability(D, r["i"], r["j"], r["z"]))),
            )
            for r in D_rows
        ]
        bf = fit_stage(data, graph, "B", b)
        df = fit_stage(data, graph, "D", d, B_fit=bf)
        draws.append(dict(B=bf, D=df))
    return dict(
        scope="Parametric observed-graph bootstrap, propagating B estimates into conditional D fits; fixed full inventory; independent binomial responses conditional on fitted models",
        seed=seed,
        repetitions=repetitions,
        draws=draws,
    )
