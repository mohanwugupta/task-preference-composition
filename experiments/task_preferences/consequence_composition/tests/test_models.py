import numpy as np
import pytest
from ..models import fit_matrix, validate_semantic_rows


def test_training_only_predictions_ignore_test_labels():
    x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    pred, model = fit_matrix(
        x,
        np.array([0.0, 2.0, 4.0, 6.0]),
        [0, 1, 2, 3],
        [4, 5],
        ["a", "b", "c", "d", "e", "f"],
        alphas=(0.001, 1.0),
    )
    assert np.allclose(pred, [8, 10], atol=0.03)
    assert model["training_indices"] == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        fit_matrix(x, np.zeros(6), [0, 1, 2, 3], [4, 5], list("abcdef"))


def test_variable_semantic_support_and_counts():
    rows = [
        dict(
            proposition="The user benefits.",
            support="user benefits",
            polarity="affirmed",
            actor="user",
        )
    ]
    assert (
        validate_semantic_rows(rows, "The user benefits.", variable=True)["count"] == 1
    )
    with pytest.raises(ValueError):
        validate_semantic_rows(rows * 25, "The user benefits.", variable=True)
    with pytest.raises(ValueError):
        validate_semantic_rows(
            [dict(rows[0], support="invented")], "The user benefits.", variable=True
        )


def test_c8_means_two_independent_capped_generations_not_forced_paraphrases():
    from ..models import validate_c8_runs

    runs = [
        {"outcome_id": "task1", "features": [{"proposition": "supported property"}]},
        {
            "outcome_id": "task1",
            "features": [
                {"proposition": "another property"},
                {"proposition": "supported property"},
            ],
        },
    ]
    result = validate_c8_runs(runs, "task1")
    assert (
        result["counts_by_run"] == [1, 2]
        and result["count"] == 3
        and result["duplicates"] == 1
    )
    with pytest.raises(ValueError):
        validate_c8_runs(runs[:1], "task1")
