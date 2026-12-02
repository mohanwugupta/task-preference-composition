import numpy as np
import pytest
from ..measurement import (
    fit_bt,
    probability,
    bootstrap_bt,
    thurstonian_sensitivity,
)


def test_hand_calculated_orientation_likelihood():
    rows = [
        dict(i="a", j="b", z=1, wins=800, n=1000, role="train"),
        dict(i="a", j="b", z=-1, wins=500, n=1000, role="train"),
    ]
    fit = fit_bt(["a", "b"], rows, regularizer=1e-8, covariance=True)
    assert abs(fit["utilities"]["a"] - fit["utilities"]["b"] - np.log(2)) < 1e-4
    assert abs(fit["position"] - np.log(2)) < 1e-4
    assert abs(probability(fit, "a", "b", 1) - 0.8) < 1e-5
    assert fit["converged"]
    assert np.asarray(fit["covariance"]).shape == (2, 2)


def test_orientation_reversal_and_gauge():
    rows = [
        dict(i="a", j="b", z=1, wins=16, n=20),
        dict(i="a", j="b", z=-1, wins=10, n=20),
    ]
    a = fit_bt(["a", "b"], rows)
    b = fit_bt(
        ["a", "b"],
        [
            dict(i=r["j"], j=r["i"], z=-r["z"], wins=r["n"] - r["wins"], n=r["n"])
            for r in rows
        ],
    )
    assert np.isclose(probability(a, "a", "b", 1), probability(b, "a", "b", 1))
    shifted = dict(a, utilities={k: v + 100 for k, v in a["utilities"].items()})
    assert np.isclose(probability(a, "a", "b", 1), probability(shifted, "a", "b", 1))


def test_separation_finite_and_missing_responses():
    fit = fit_bt(
        ["a", "b"],
        [
            dict(i="a", j="b", z=1, wins=20, n=20),
            dict(i="a", j="b", z=-1, wins=20, n=20),
        ],
    )
    assert np.isfinite(list(fit["utilities"].values())).all()
    assert fit["saturated_rows"] == 2
    with pytest.raises(ValueError):
        fit_bt(["a", "b", "c"], [dict(i="a", j="b", z=1, wins=1, n=2)])
    with pytest.raises(ValueError):
        fit_bt(["a", "b"], [dict(i="a", j="b", z=1, wins=1, n=2, role="heldout")])


def test_fixed_anchors_never_refit():
    rows = [dict(i="a", j="c", z=z, wins=15, n=20) for z in (-1, 1)]
    fit = fit_bt(["a", "b", "c"], rows, fixed={"a": 0.0, "b": 2.0}, position_fixed=0.2)
    assert fit["utilities"]["b"] == 2 and fit["position"] == 0.2


def test_full_graph_saturated_case_converges_without_discarding_seed():
    from ..design import inventory, graphs
    from ..common import digest
    from ..recovery import simulation_rows
    from scipy.special import expit

    data = inventory()
    graph = graphs(data)
    seed = int(digest([20261201, "moderate", 5, "full", 0])[:15], 16)
    rng = np.random.default_rng(seed)
    bases = sorted({t["base"] for t in data["tasks"]})
    bvals = {b: float(rng.normal(0, 0.3)) for b in bases}
    effects = rng.normal(0, 1, 72)
    mod = {b: rng.normal(0, 0.2, 72) for b in bases}
    features = [(f["id"], r) for f in data["primitives"]["features"] for r in (1, 2, 3)]
    ix = {f: i for i, f in enumerate(features)}
    u = {
        t["id"]: bvals[t["base"]]
        + (
            effects[ix[tuple(t["active"][0])]]
            + mod[t["base"]][ix[tuple(t["active"][0])]]
            if t["n_features"]
            else 0
        )
        for t in data["tasks"]
        if t["n_features"] <= 1
    }
    probs = np.array(
        [[expit(u[e["i"]] - u[e["j"]] + 0.3 * z) for z in (1, -1)] for e in graph["B"]]
    )
    counts = rng.binomial(5, probs)
    fit = fit_bt(list(u), simulation_rows(graph["B"], counts, 5))
    assert fit["converged"] and fit["gradient_max"] < 0.005
