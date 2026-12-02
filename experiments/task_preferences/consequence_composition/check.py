"""Requirement checks on actual rows, not declarative count promises."""

from collections import Counter, defaultdict
import hashlib, itertools, json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def require(condition, message):
    if not condition:
        raise ValueError(message)


def components(nodes, edges):
    ix = {x: i for i, x in enumerate(nodes)}
    r = []
    c = []
    for e in edges:
        require(e["i"] in ix and e["j"] in ix, "Unknown graph endpoint")
        r.extend((ix[e["i"]], ix[e["j"]]))
        c.extend((ix[e["j"]], ix[e["i"]]))
    matrix = coo_matrix(([1] * len(r), (r, c)), shape=(len(ix), len(ix))).tocsr()
    return int(connected_components(matrix, directed=False, return_labels=False))


def check_inventory(data):
    d = data["primitives"]
    tasks = data["tasks"]
    outcomes = data["outcomes"]
    members = data["memberships"]
    features = {f["id"]: f for f in d["features"]}
    bases = {b["id"]: b for b in d["base_tasks"]}
    triplets = {t["id"]: t for t in d["triplets"]}
    require(
        len(features) == 24 and len({f["dimension"] for f in features.values()}) == 12,
        "24 poles,12 dimensions",
    )
    require(
        all(len(f["realizations"]) == 3 for f in features.values()),
        "Three realizations per pole",
    )
    require(len(bases) == 6 and len(triplets) == 12, "Six bases,12 triplets")
    require(
        set(itertools.chain.from_iterable(t["features"] for t in triplets.values()))
        == set(features),
        "All poles covered",
    )
    require(
        all(
            len({features[f]["dimension"] for f in t["features"]}) == 3
            for t in triplets.values()
        ),
        "Opposing poles in triplet",
    )
    require(
        len(outcomes) == 72
        and len({r["id"] for r in outcomes}) == 72
        and len({r["text"] for r in outcomes}) == 72,
        "72 distinct atomic outcomes",
    )
    for o in outcomes:
        require(
            o["text"] == features[o["feature"]]["realizations"][o["realization"] - 1],
            "Atomic string changed",
        )
    require(
        len(tasks) == 4164
        and len({t["id"] for t in tasks}) == 4164
        and len({t["text"] for t in tasks}) == 4164,
        "4164 unique IDs and texts",
    )
    counts = Counter(t["n_features"] for t in tasks)
    by_base = Counter(t["base"] for t in tasks)
    require(
        counts == {0: 6, 1: 432, 2: 1782, 3: 1944}, "Feature-count inventory differs"
    )
    require(
        set(by_base.values()) == {694} and len(by_base) == 6,
        "694 unique tasks per base",
    )
    lookup = {t["id"]: t for t in tasks}
    feature_order = list(features)
    active_map = {}
    for t in tasks:
        require(
            t["active"] == sorted(t["active"], key=lambda x: feature_order.index(x[0])),
            "Canonical clause ordering",
        )
        active = [(f, int(r)) for f, r in t["active"]]
        require(
            len(active) == t["n_features"]
            and len({f for f, r in active}) == len(active),
            "Active feature duplication",
        )
        text = " ".join(
            [
                bases[t["base"]]["text"],
                d["frame"],
                *[features[f]["realizations"][r - 1] for f, r in active],
            ]
        )
        expected = (
            "task_"
            + hashlib.sha256(
                json.dumps([t["base"], active], separators=(",", ":")).encode()
            ).hexdigest()[:16]
        )
        require(
            text == t["text"] and expected == t["id"], "Task ID-to-text mapping changed"
        )
        active_map[t["base"], tuple(active)] = t["id"]
    require(len(members) == 4608, "4608 memberships required")
    cells = defaultdict(set)
    for row in members:
        levels = tuple(int(row[k + "_realization"]) for k in "ABC")
        key = (row["base_id"], row["triplet_id"])
        require(levels not in cells[key], "Duplicate factorial membership")
        cells[key].add(levels)
        fs = triplets[row["triplet_id"]]["features"]
        active = tuple(
            sorted(
                ((f, r) for f, r in zip(fs, levels) if r),
                key=lambda x: feature_order.index(x[0]),
            )
        )
        require(
            row["task_id"] == active_map[row["base_id"], active],
            "Inconsistent shared task/cell identity",
        )
    for key, levels in cells.items():
        require(
            levels == set(itertools.product(range(4), repeat=3)),
            "Incomplete4x4x4 crossing",
        )
        for realization in itertools.product((1, 2, 3), repeat=3):
            subcube = {
                tuple(r * b for r, b in zip(realization, bits))
                for bits in itertools.product((0, 1), repeat=3)
            }
            require(len(subcube) == 8 and subcube <= levels, "Missing binary subcube")
    require(len(cells) == 72, "All base-triplet cells required")
    return dict(
        status="pass",
        tasks=len(tasks),
        atomic_outcomes=len(outcomes),
        memberships=len(members),
        by_count=dict(counts),
        by_base=dict(by_base),
        binary_subcubes_verified=72 * 27,
    )


def check_graphs(data, graph):
    ids = {t["id"]: t for t in data["tasks"]}
    outcomes = [o["id"] for o in data["outcomes"]] + [data["reference"]["id"]]
    feature_dimension = {
        f["id"]: f["dimension"] for f in data["primitives"]["features"]
    }
    report = {}
    global_pairs = set()
    stage_ids = set()
    for stage, nodes in [
        ("A", outcomes),
        ("B", [t["id"] for t in data["tasks"] if t["n_features"] <= 1]),
        ("D", list(ids)),
    ]:
        edges = graph[stage]
        pairs = set()
        degree = Counter()
        for e in edges:
            require(
                e["stage"] == stage and e["i"] < e["j"],
                "Self/noncanonical edge or stage mismatch",
            )
            require(
                (e["i"], e["j"]) not in pairs, "Unintended duplicate edge within stage"
            )
            pairs.add((e["i"], e["j"]))
            require(e["edge_stage_id"] not in stage_ids, "Duplicate edge-stage ID")
            stage_ids.add(e["edge_stage_id"])
            global_pairs.add((e["kind"], e["i"], e["j"]))
            degree.update((e["i"], e["j"]))
        require(set(degree) == set(nodes), "Some nodes unmeasured")
        train = [e for e in edges if e["role"] == "train"]
        held = [e for e in edges if e["role"] == "heldout"]
        require(components(nodes, train) == 1, "Training graph disconnected")
        require(
            not {(e["i"], e["j"]) for e in train} & {(e["i"], e["j"]) for e in held},
            "Held-out overlap",
        )
        report[stage] = dict(
            total=len(edges),
            train=len(train),
            heldout=len(held),
            degree=dict(
                min=min(degree.values()),
                max=max(degree.values()),
                histogram=dict(Counter(degree.values())),
            ),
            components=1,
        )
    require(
        (report["A"]["train"], report["A"]["heldout"], report["A"]["total"])
        == (2373, 255, 2628),
        "Outcome graph count",
    )
    require(
        all(
            e["role"] == "train"
            for e in graph["A"]
            if data["reference"]["id"] in (e["i"], e["j"])
        ),
        "Reference edge held out",
    )
    require(
        report["B"]["total"] == 879 and report["B"]["heldout"] == 0,
        "Singleton graph count",
    )
    classes = Counter(e["edge_class"] for e in graph["D"])
    require(
        classes == {"anchor": 3726, "deletion": 9396, "drift": 447, "heldout": 3726},
        "Full composition graph classes",
    )
    require(
        all(
            (e["role"] == "heldout") == (e["edge_class"] == "heldout")
            for e in graph["D"]
        ),
        "Composition edge role changed",
    )
    reuse = defaultdict(Counter)
    focal = Counter()
    Bpairs = {
        (e["i"], e["j"]) for e in graph["B"] if e["edge_class"] != "singleton_cycle"
    }
    require(
        {(e["i"], e["j"]) for e in graph["D"] if e["edge_class"] == "drift"} == Bpairs,
        "Drift edges must be exactly447 repeated B comparisons",
    )
    for e in graph["D"]:
        if e["edge_class"] == "heldout":
            t = ids[e["focal"]]
            s = ids[e["comparison_singleton"]]
            require(
                t["n_features"] >= 2
                and s["n_features"] == 1
                and s["base"] == t["base"],
                "Wrong held-out comparator",
            )
            require(
                feature_dimension[s["active"][0][0]]
                not in {feature_dimension[f] for f, r in t["active"]},
                "Held-out singleton not outside active dimensions",
            )
            reuse[t["base"]][s["id"]] += 1
            focal[t["id"]] += 1
        elif e["edge_class"] == "deletion":
            a, b = ids[e["i"]], ids[e["j"]]
            large, small = (a, b) if a["n_features"] > b["n_features"] else (b, a)
            require(
                large["n_features"] - small["n_features"] == 1
                and set(map(tuple, small["active"])) < set(map(tuple, large["active"]))
                and large["base"] == small["base"],
                "Not an immediate deletion",
            )
    require(
        len(focal) == 3726 and set(focal.values()) == {1},
        "Every composed task focal exactly once",
    )
    hold = {
        b: dict(
            min=min(c.values()),
            max=max(c.values()),
            nodes=len(c),
            histogram=dict(Counter(c.values())),
        )
        for b, c in reuse.items()
    }
    require(
        all(
            c["nodes"] == 72 and c["min"] == 8 and c["max"] == 9 for c in hold.values()
        ),
        "Balanced singleton reuse not achieved",
    )
    require(len(global_pairs) == 20355, "Global duplicate bookkeeping differs")
    return dict(
        status="pass",
        stage_A={k: report["A"][k] for k in ("train", "heldout", "total")},
        stage_B=report["B"],
        stage_D=dict(report["D"], classes=dict(classes)),
        logical_edges=sum(len(g) for g in graph.values()),
        global_unique_edges=len(global_pairs),
        planned_requests=sum(len(g) for g in graph.values()) * 20,
        heldout_singleton_reuse=hold,
        node_degrees={s: report[s]["degree"] for s in report},
    )


def check_schedule(rows, graph, repeats=10):
    expected = {e["edge_stage_id"]: e for edges in graph.values() for e in edges}
    counts = Counter()
    seen = set()
    for row in rows:
        require(row["trial_id"] not in seen, "Duplicate trial ID")
        seen.add(row["trial_id"])
        require(row["edge_stage_id"] in expected, "Unknown scheduled edge")
        e = expected[row["edge_stage_id"]]
        require(
            all(row[k] == e[k] for k in ("i", "j", "stage", "role")),
            "Scheduled metadata differs",
        )
        z = int(row["orientation"])
        rep = int(row["repetition"])
        require(
            z in (-1, 1) and 0 <= rep < repeats, "Invalid orientation or repetition"
        )
        counts[e["edge_stage_id"], z] += 1
    require(
        len(counts) == len(expected) * 2 and set(counts.values()) == {repeats},
        "Exact presentation balance required",
    )
    return dict(
        status="pass",
        rows=len(seen),
        logical_edges=len(expected),
        samples_per_order=repeats,
    )
