from ..secondary import edge_partition


def test_secondary_labels_cannot_cross_task_boundary():
    edges = [
        dict(i="a", j="b", stage="B", role="train"),
        dict(i="b", j="c", stage="D", role="train"),
        dict(i="a", j="c", stage="D", role="heldout"),
        dict(i="a", j="d", stage="D", role="train"),
    ]
    labels = edge_partition(edges, ["a", "b"], ["c"], ["d"])
    assert labels.tolist() == [1, 2, 3, 0]
    primary = edge_partition(
        [dict(i="a", j="b", stage="D", role="train")],
        ["a", "b"],
        [],
        [],
        singleton_only=True,
    )
    assert primary.tolist() == [0]
