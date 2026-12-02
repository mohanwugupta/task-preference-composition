import copy
from pathlib import Path
import pytest
from ..design import inventory, graphs, schedules, split_manifests
from ..check import check_inventory, check_graphs


@pytest.fixture(scope="module")
def data():
    return inventory()


@pytest.fixture(scope="module")
def graph(data):
    return graphs(data)


def test_exact_inventory(data):
    report = check_inventory(data)
    assert report["tasks"] == 4164
    assert report["atomic_outcomes"] == 72
    assert report["memberships"] == 4608
    assert report["by_count"] == {0: 6, 1: 432, 2: 1782, 3: 1944}
    assert all(n == 694 for n in report["by_base"].values())


def test_malformed_inventory_and_text_edits_fail(data):
    for mode in ("missing", "text", "levels"):
        bad = copy.deepcopy(data)
        if mode == "missing":
            bad["tasks"].pop()
        elif mode == "text":
            bad["tasks"][0]["text"] += " Extra deliverable."
        else:
            bad["memberships"][0]["A_realization"] = 2
        with pytest.raises(ValueError):
            check_inventory(bad)


def test_full_graphs_and_holdouts(data, graph):
    report = check_graphs(data, graph)
    assert report["stage_A"] == {"train": 2373, "heldout": 255, "total": 2628}
    assert report["stage_B"]["total"] == 879
    assert report["stage_D"]["classes"] == {
        "anchor": 3726,
        "deletion": 9396,
        "drift": 447,
        "heldout": 3726,
    }
    assert report["logical_edges"] == 20802
    assert report["global_unique_edges"] == 20355
    assert report["planned_requests"] == 416040
    for base, counts in report["heldout_singleton_reuse"].items():
        assert counts["min"] == 8 and counts["max"] == 9


def test_edge_order_balance_and_trial_ids(graph):
    seen = set()
    counts = {}
    for row in schedules(graph):
        assert row["trial_id"] not in seen
        seen.add(row["trial_id"])
        key = (row["edge_stage_id"], row["orientation"])
        counts[key] = counts.get(key, 0) + 1
    assert len(seen) == 416040
    assert set(counts.values()) == {10}


def test_heldout_overlap_rejected(data, graph):
    bad = copy.deepcopy(graph)
    bad["D"][0]["role"] = "heldout"
    with pytest.raises(ValueError):
        check_graphs(data, bad)


def test_grouped_splits_have_no_id_leakage(data):
    for scheme, fold, train, test, purged in split_manifests(data):
        assert set(train).isdisjoint(test)
        assert set(train).isdisjoint(purged)
        assert set(test).isdisjoint(purged)
        assert set(train) | set(test) | set(purged) == {t["id"] for t in data["tasks"]}
