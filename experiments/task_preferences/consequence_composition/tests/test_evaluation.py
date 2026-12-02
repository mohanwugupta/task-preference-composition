import numpy as np
import pytest
from ..evaluation import paired_logloss, stage_rows
from ..design import inventory, graphs


def test_response_weighted_loss_and_heldout_fit_rejection():
    rows = [
        dict(i="a", j="b", z=1, n=10, wins=5),
        dict(i="a", j="b", z=-1, n=30, wins=15),
    ]
    scores = paired_logloss(rows, [0.5, 0.5], [0.75, 0.75], repetitions=20)
    assert np.isclose(scores["model_logloss"], np.log(2))
    assert scores["difference"] < 0 and scores["valid_responses"] == 40
    graph = graphs(inventory())
    e = next(e for e in graph["D"] if e["role"] == "heldout")
    with pytest.raises(ValueError):
        stage_rows([dict(i=e["i"], j=e["j"], z=1, wins=5, n=10)], graph, "D")


def test_joint_bootstrap_propagates_b_anchor_uncertainty():
    from ..evaluation import joint_bootstrap

    data = {
        "tasks": [
            {"id": "a", "n_features": 0},
            {"id": "b", "n_features": 1},
            {"id": "c", "n_features": 2},
        ]
    }
    graph = {
        "B": [{"i": "a", "j": "b", "role": "train"}],
        "D": [
            {"i": "a", "j": "c", "role": "train"},
            {"i": "b", "j": "c", "role": "train"},
        ],
    }
    B = [dict(i="a", j="b", z=z, n=20, wins=8) for z in (1, -1)]
    D = [
        dict(i=i, j="c", z=z, n=20, wins=w)
        for i, w in [("a", 5), ("b", 10)]
        for z in (1, -1)
    ]
    draws = joint_bootstrap(data, graph, B, D, repetitions=4)["draws"]
    assert len({r["B"]["utilities"]["b"] for r in draws}) > 1
    assert all(r["D"]["fixed_utilities"] == r["B"]["utilities"] for r in draws)
