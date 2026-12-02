from ..review import review_rows, render
from ..design import inventory


def test_review_preserves_exact_text_and_excludes_source_values():
    data = inventory()
    rows = review_rows(data)
    assert len(rows) == 4237
    assert {r["text"] for r in rows if r["kind"] == "task"} == {
        r["text"] for r in data["tasks"]
    }
    html = render(data)
    assert "luna_source_augmented_utility" not in html
    assert "exportReviews" in html and "full factorial" in html
    assert (
        "source_relation" not in html
    )  # source scores/lineage not needed in blind display
