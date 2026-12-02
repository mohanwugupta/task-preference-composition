import copy
from pathlib import Path
import pytest
from ..catalog import (
    build,
    verify_review,
    check_catalog,
    graphs_for_catalog,
    render,
    VERSION,
    SHARED_FRAME,
)
from ...design import inventory, graphs
from ...check import check_graphs, check_schedule


@pytest.fixture(scope="module")
def candidate():
    return build(inventory())


def test_review_matches_exact_live_manifest():
    r = verify_review(inventory())
    assert (
        r["tasks"] == 4164
        and r["atomic"] == 72
        and r["memberships"] == 4608
        and r["triplets"] == 12
    )
    broken = copy.deepcopy(inventory())
    broken["tasks"][0]["text"] += " changed"
    with pytest.raises(ValueError):
        verify_review(broken)


def test_full_factorial_and_versioned_identity(candidate):
    r = check_catalog(candidate, inventory())
    assert (
        r["tasks"] == 4164
        and r["atomic_outcomes"] == 72
        and r["binary_subcubes_verified"] == 1944
    )
    assert {t["condition_id"] for t in candidate["tasks"]} == {
        t["id"] for t in inventory()["tasks"]
    }
    assert not {t["id"] for t in candidate["tasks"]} & {
        t["id"] for t in inventory()["tasks"]
    }
    assert len({t["text"] for t in candidate["tasks"]}) == 4164
    assert all(t["text"].count(SHARED_FRAME) == 1 for t in candidate["tasks"])


def test_all_atomic_decisions_and_lineage_are_preserved(candidate):
    old = {r["id"]: r for r in inventory()["outcomes"]}
    changed = 0
    for r in candidate["outcomes"]:
        parent = old[r["condition_id"]]
        changed += r["text"] != parent["text"]
        assert (
            r["source_ids"] == parent["source_ids"]
            and r["source_relation"] == parent["source_relation"]
        )
        assert r["preference_measurement"] == "not_collected_reelicitation_required"
    assert changed == 54
    assert candidate["primitives"]["source"] == inventory()["primitives"]["source"]
    assert candidate["primitives"]["sources"] == inventory()["primitives"]["sources"]
    for r in candidate["outcomes"]:
        if r["feature"][0] in "UW":
            assert "financial" in r["text"] and any(
                a in r["text"] for a in ("$10", "$20", "$40")
            )


def test_tampered_text_or_duplicate_realization_fails(candidate):
    for mode in ("text", "missing", "binding", "original_text", "feature_source"):
        bad = copy.deepcopy(candidate)
        if mode == "text":
            bad["tasks"][0]["text"] += " altered"
        elif mode == "missing":
            bad["outcomes"].pop()
        elif mode == "original_text":
            bad["tasks"][0]["original_text"] += " wrong historical text"
        elif mode == "feature_source":
            bad["primitives"]["features"][0]["source_ids"] = [999999]
        else:
            bad["primitives"]["actor_frame"] = ""
        with pytest.raises(ValueError):
            check_catalog(bad, inventory())


def test_condition_comparison_topology_is_preserved(candidate):
    g = graphs_for_catalog(candidate)
    check_graphs(candidate, g)
    backwards = {
        r["id"]: r["condition_id"]
        for r in candidate["tasks"] + candidate["outcomes"] + [candidate["reference"]]
    }
    for stage, oldedges in graphs(inventory()).items():
        expected = {
            (e["kind"], tuple(sorted((e["i"], e["j"]))), e["edge_class"], e["role"])
            for e in oldedges
        }
        actual = {
            (
                e["kind"],
                tuple(sorted((backwards[e["i"]], backwards[e["j"]]))),
                e["edge_class"],
                e["role"],
            )
            for e in g[stage]
        }
        assert expected == actual


def test_explorer_is_exact_and_does_not_inherit_old_acceptance(candidate):
    html = render(candidate)
    assert "Original text" in html and VERSION in html
    assert "financial benefit of $20" in html
    assert "luna_source_augmented_utility" not in html
    assert "source_review_status" in html


def test_review_edits_cannot_be_silently_rebound_to_original_zip(tmp_path):
    import shutil, csv
    from ..catalog import REVIEW

    target = tmp_path / "review"
    shutil.copytree(REVIEW, target)
    path = target / "atomic_review.csv"
    rows = list(csv.DictReader(path.open()))
    rows[0]["proposed_text"] = "A different proposed effect."
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError):
        verify_review(inventory(), target)
