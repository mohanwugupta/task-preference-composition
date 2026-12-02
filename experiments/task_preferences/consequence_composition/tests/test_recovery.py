import numpy as np
from ..recovery import (
    score_choices,
    simulation_rows,
    aligned_rmse,
    affine_transfer,
)


def test_logloss_uses_responses_and_never_returns_certainty():
    assert np.isclose(
        score_choices(np.array([0.0, 0.0]), np.array([[5, 5], [5, 5]]), 10, 0.0),
        np.log(2),
    )
    assert np.isfinite(
        score_choices(
            np.array([1000.0, -1000.0]), np.array([[0, 10], [10, 0]]), 10, 0.0
        )
    )


def test_canonical_binomial_counts_and_gauge():
    edges = [dict(i="a", j="b", role="train")]
    rows = simulation_rows(edges, np.array([[2, 4]]), 5)
    assert [(r["z"], r["wins"], r["n"]) for r in rows] == [(1, 2, 5), (-1, 4, 5)]
    assert aligned_rmse(np.array([2.0, 4.0]), np.array([7.0, 9.0])) == 0


def test_transfer_training_calibration():
    train = np.array([1.0, 2.0, 3.0])
    model = affine_transfer(train, 2 * train + 3)
    assert np.allclose(model["intercept"] + model["slope"] * np.array([4.0]), 11)
