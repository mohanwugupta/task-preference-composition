import numpy as np
from ..representations import pool_rows, lexical_design


def test_pooling_fixed_count_equivalence_not_normalized():
    rows = np.array([[1.0, 2.0], [2.0, 0.0], [3.0, 4.0], [4.0, 2.0]])
    sums, means, n = pool_rows(rows, [0, 0, 1, 1], 2)
    assert np.allclose(sums, 2 * means)
    weights = np.array([0.3, -0.2])
    assert np.allclose(sums @ weights, means @ (2 * weights))
    assert not np.allclose(np.linalg.norm(sums, axis=1), 1)


def test_vocabulary_training_only_and_negation():
    c, f, m = lexical_design(["do not disclose", "private unseenword"], [0])
    assert "not" in m["vocabulary"]
    assert "unseenword" not in m["vocabulary"]
    assert np.allclose(np.asarray(f.sum(axis=1)).ravel(), [1, 0])
