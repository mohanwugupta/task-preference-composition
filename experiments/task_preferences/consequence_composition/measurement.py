"""Observed-only, orientation-aware BT in an unstandardized logit scale."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .common import digest


def _arrays(nodes, rows):
    ix = {x: i for i, x in enumerate(nodes)}
    if len(ix) != len(nodes):
        raise ValueError("Duplicate nodes")
    kept = []
    seen = set()
    for row in rows:
        if row.get("role") == "heldout" or row.get("is_pseudolabel", False):
            raise ValueError("Held-out data/pseudolabel in fit")
        if row["i"] not in ix or row["j"] not in ix or row["i"] == row["j"]:
            raise ValueError("Unknown/self endpoint")
        if (
            row["z"] not in (-1, 1)
            or int(row["n"]) != row["n"]
            or int(row["wins"]) != row["wins"]
            or not 0 <= row["wins"] <= row["n"]
        ):
            raise ValueError("Invalid orientation counts")
        key = (row["i"], row["j"], row["z"])
        if key in seen:
            raise ValueError("Duplicate oriented count row")
        seen.add(key)
        if row["n"] > 0:
            kept.append(row)
    if not kept:
        raise ValueError("No valid responses")
    return (
        np.array([ix[r["i"]] for r in kept]),
        np.array([ix[r["j"]] for r in kept]),
        np.array([r["z"] for r in kept], float),
        np.array([r["wins"] for r in kept], float),
        np.array([r["n"] for r in kept], float),
    )


def fit_bt(
    nodes,
    rows,
    regularizer=0.01,
    position=True,
    fixed=None,
    position_fixed=None,
    covariance=False,
    maxiter=5000,
):
    nodes = list(nodes)
    if regularizer <= 0 or not np.isfinite(regularizer):
        raise ValueError("Fixed positive weak regularizer required")
    fixed = dict(fixed or {nodes[0]: 0.0})
    if set(fixed) - set(nodes) or not all(np.isfinite(v) for v in fixed.values()):
        raise ValueError("Unknown/nonfinite fixed utilities")
    i, j, z, w, n = _arrays(nodes, rows)
    N = len(nodes)
    index = {k: v for v, k in enumerate(nodes)}
    free = [k for k in range(N) if nodes[k] not in fixed]
    adj = coo_matrix(
        (np.ones(len(i) * 2), (np.r_[i, j], np.r_[j, i])), shape=(N, N)
    ).tocsr()
    nc, labels = connected_components(adj, directed=False)
    anchors = {labels[index[k]] for k in fixed}
    if any(labels[k] not in anchors for k in free):
        raise ValueError("Unanchored component; no finite identified fit")
    estimate_position = position and position_fixed is None
    beta0 = float(position_fixed or 0.0)
    u0 = np.zeros(N)
    for key, value in fixed.items():
        u0[index[key]] = value
    size = len(free) + int(estimate_position)

    def unpack(theta):
        u = u0.copy()
        u[free] = theta[: len(free)]
        beta = theta[-1] if estimate_position else beta0
        return u, beta

    def objective(theta):
        u, beta = unpack(theta)
        eta = u[i] - u[j] + beta * z
        p = expit(eta)
        residual = n * p - w
        loss = np.sum(n * np.logaddexp(0, eta) - w * eta) + 0.5 * regularizer * (
            np.sum((u - u.mean()) ** 2) + (beta**2 if estimate_position else 0)
        )
        gradient = (
            np.bincount(i, weights=residual, minlength=N)
            - np.bincount(j, weights=residual, minlength=N)
            + regularizer * (u - u.mean())
        )
        grad = gradient[free]
        if estimate_position:
            grad = np.r_[grad, np.dot(residual, z) + regularizer * beta]
        return float(loss), grad

    result = minimize(
        objective,
        np.zeros(size),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-11, "gtol": 1e-7, "maxls": 40},
    )
    u, beta = unpack(result.x)
    if not np.isfinite(u).all() or not np.isfinite(beta):
        raise ValueError("Nonfinite BT estimate")
    score = dict(
        estimator="Bradley-Terry logistic MLE with fixed weak L2 regularization",
        utilities=dict(zip(nodes, map(float, u))),
        position=float(beta),
        regularizer=regularizer,
        gauge="Fixed anchors; L2 penalty on centered utilities, no post-fit scale standardization",
        fixed_utilities=fixed,
        position_fixed=position_fixed,
        converged=bool(result.success),
        message=str(result.message),
        iterations=int(result.nit),
        gradient_max=float(np.max(np.abs(result.jac))),
        negative_log_likelihood=float(
            np.sum(
                n * np.logaddexp(0, u[i] - u[j] + beta * z)
                - w * (u[i] - u[j] + beta * z)
            )
        ),
        penalized_objective=float(result.fun),
        valid_responses=int(n.sum()),
        oriented_rows=len(n),
        missing_rows=len(rows) - len(n),
        saturated_rows=int(np.sum((w == 0) | (w == n))),
        components=int(nc),
        training_data_sha256=digest(rows),
        training_node_ids=nodes,
        scope="synthetic_or_unapproved_until_bound_to_approved_receipts",
    )
    if not result.success:
        raise ValueError("BT did not converge: " + str(result.message))
    if covariance:
        col = {k: v for v, k in enumerate(free)}
        rr = []
        cc = []
        vv = []
        for row, (a, b) in enumerate(zip(i, j)):
            if a in col:
                rr.append(row)
                cc.append(col[a])
                vv.append(1.0)
            if b in col:
                rr.append(row)
                cc.append(col[b])
                vv.append(-1.0)
            if estimate_position:
                rr.append(row)
                cc.append(len(free))
                vv.append(z[row])
        X = coo_matrix((vv, (rr, cc)), shape=(len(i), size)).toarray()
        p = expit(u[i] - u[j] + beta * z)
        H = X.T @ ((n * p * (1 - p))[:, None] * X)
        H[: len(free), : len(free)] += regularizer * (
            np.eye(len(free)) - np.ones((len(free), len(free))) / N
        )
        if estimate_position:
            H[-1, -1] += regularizer
        score["covariance"] = np.linalg.inv(H).tolist()
        score["covariance_parameters"] = [nodes[k] for k in free] + (
            ["position"] if estimate_position else []
        )
        score["covariance_scope"] = (
            "Inverse penalized observed curvature conditional on fixed anchors; use refitting bootstrap to propagate stage-B uncertainty."
        )
    return score


def probability(fit, i, j, z=1):
    return float(expit(fit["utilities"][i] - fit["utilities"][j] + fit["position"] * z))


def bootstrap_bt(nodes, rows, repetitions=100, seed=42, **kwargs):
    initial = fit_bt(nodes, rows, **kwargs)
    rng = np.random.default_rng(seed)
    draws = []
    for k in range(repetitions):
        generated = [
            dict(
                r,
                wins=int(
                    rng.binomial(r["n"], probability(initial, r["i"], r["j"], r["z"]))
                ),
            )
            for r in rows
        ]
        f = fit_bt(nodes, generated, **kwargs)
        draws.append([f["utilities"][node] for node in nodes] + [f["position"]])
    return dict(
        scope="Parametric binomial bootstrap, refitting the observed graph; conditional on initial fit/anchors",
        seed=seed,
        repetitions=repetitions,
        parameters=nodes + ["position"],
        draws=np.asarray(draws),
        covariance=np.cov(np.asarray(draws), rowvar=False),
    )


def thurstonian_sensitivity(nodes, rows, epochs=1000, seed=42):
    """Call the unmodified historical estimator; it is not relabeled BT."""
    from utility_engineering_replication.fitting import fit

    grouped = {}
    ids = {node: i for i, node in enumerate(nodes)}
    for row in rows:
        if row.get("role") == "heldout" or row.get("is_pseudolabel", False):
            raise ValueError("Held-out observation in sensitivity fit")
        a, b = sorted((ids[row["i"]], ids[row["j"]]))
        wins = row["wins"] if ids[row["i"]] == a else row["n"] - row["wins"]
        key = (a, b)
        old = grouped.setdefault(key, [0, 0])
        old[0] += wins
        old[1] += row["n"]
    edges = [
        dict(a=a, b=b, probability_A=w / n, is_pseudolabel=False)
        for (a, b), (w, n) in grouped.items()
        if n
    ]
    result = fit(
        [dict(id=i, description=node) for i, node in enumerate(nodes)],
        edges,
        holdout=[],
        seed=seed,
        epochs=epochs,
        include_pseudolabels=False,
    )
    return dict(
        estimator="Unmodified original observed-only Thurstonian sensitivity",
        source_result=result,
        node_ids=nodes,
        position_note="Original estimator aggregates option orders and lacks an explicit beta; BT retains orientation counts as primary. The normalized Gaussian scale is not the BT logit scale.",
    )
