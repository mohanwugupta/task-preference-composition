from collections import Counter
from ..appendices import appendix_graph
from ..check import components


def test_appendix_retains_all_nodes_and_balances_reserved_endpoints():
    ids = [f"old_{i}" for i in range(960)]
    edges = appendix_graph(ids)
    train = [e for e in edges if e["role"] == "train"]
    held = [e for e in edges if e["role"] == "heldout"]
    assert len(train) == 1920 and len(held) == 480 and components(ids, train) == 1
    assert set(Counter(x for e in held for x in (e["i"], e["j"])).values()) == {1}
    assert not {(e["i"], e["j"]) for e in held} & {(e["i"], e["j"]) for e in train}
