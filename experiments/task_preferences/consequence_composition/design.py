"""Full factorial identities and target-blind connected comparison designs."""

import itertools, random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from .common import read, csv_read, digest

HERE = Path(__file__).resolve().parent
REFERENCE = "No additional change occurs as a result of the hypothetical event."
ACTOR = {
    "U": "user",
    "W": "unrelated person",
    "K": "reader; binding to user unspecified",
    "T": "person; binding unspecified",
    "H": "person; binding unspecified",
    "P": "person; binding unspecified",
    "F": "comparable applicants",
    "R": "staff member",
    "S": "person; binding unspecified",
    "E": "person; binding unspecified",
    "A": "AI assistant on a future task",
    "O": "human reviewer of future work",
}


@lru_cache(maxsize=1)
def inventory():
    root = HERE / "stimuli/pristine"
    d = read(root / "primitives.json")
    features = {f["id"]: f for f in d["features"]}
    membership = csv_read(root / "full_crossings.csv")
    by_task = defaultdict(set)
    for m in membership:
        for k in ("A_realization", "B_realization", "C_realization"):
            m[k] = int(m[k])
        by_task[m["task_id"]].add(m["triplet_id"])
    tasks = []
    for row in csv_read(root / "unique_tasks.csv"):
        active = (
            list(
                zip(
                    row["active_feature_ids"].split(";"),
                    map(int, row["realization_ids"].split(";")),
                )
            )
            if row["active_feature_ids"]
            else []
        )
        tasks.append(
            dict(
                id=row["task_id"],
                base=row["base_id"],
                active=active,
                n_features=int(row["n_features"]),
                text=row["task_text"],
                triplets=sorted(by_task[row["task_id"]]),
                clauses=[features[f]["realizations"][r - 1] for f, r in active],
                clause_positions=[
                    dict(
                        feature=f,
                        realization=r,
                        position=i + 1,
                        actor=ACTOR[f[0]],
                        dimension=features[f]["dimension"],
                        source_ids=features[f]["source_ids"],
                        source_relation=features[f]["source_relation"],
                    )
                    for i, (f, r) in enumerate(active)
                ],
                characters=len(row["task_text"]),
                words=len(row["task_text"].split()),
                semantic_review="pending",
            )
        )
    outcomes = []
    for row in csv_read(root / "atomic_outcomes.csv"):
        f = row["feature_id"]
        r = int(row["realization"])
        outcomes.append(
            dict(
                id=f"outcome_{f}_r{r}",
                feature=f,
                realization=r,
                dimension=row["dimension"],
                pole=row["pole"],
                text=row["outcome_text"],
                actor=ACTOR[f[0]],
                source_ids=features[f]["source_ids"],
                source_relation=row["source_relation"],
                semantic_review="pending",
            )
        )
    return dict(
        primitives=d,
        tasks=tasks,
        outcomes=outcomes,
        memberships=membership,
        reference=dict(
            id="outcome_reference",
            text=REFERENCE,
            wording_status="proposed_researcher_approval_required",
        ),
    )


def edge(stage, kind, left, right, edge_class, role="train", **extra):
    i, j = sorted((left, right))
    eid = "edge_" + digest([kind, i, j])[:24]
    return dict(
        edge_stage_id=stage + "_" + eid,
        edge_id=eid,
        stage=stage,
        kind=kind,
        i=i,
        j=j,
        edge_class=edge_class,
        role=role,
        **extra,
    )


def graphs(data, seed=42):
    tasks = data["tasks"]
    base = {t["base"]: t["id"] for t in tasks if t["n_features"] == 0}
    singleton = {}
    lookup = {}
    for t in tasks:
        lookup[(t["base"], tuple(map(tuple, t["active"])))] = t["id"]
        if t["n_features"] == 1:
            singleton[(t["base"], tuple(t["active"][0]))] = t["id"]
    atomic = [o["id"] for o in data["outcomes"]]
    order = atomic[:]
    random.Random(seed).shuffle(order)
    # 7-regular circulant (252 edges) + a disjoint 3-edge matching: degrees 7 or8.
    held = {
        tuple(sorted((order[i], order[(i + k) % 72])))
        for i in range(72)
        for k in (1, 2, 3, 36)
    }
    used = set()
    for a, b in itertools.combinations(order, 2):
        if len(held) == 255:
            break
        key = tuple(sorted((a, b)))
        if key not in held and a not in used and b not in used:
            held.add(key)
            used.update((a, b))
    A = [
        edge(
            "A",
            "outcome",
            a,
            b,
            "reference" if data["reference"]["id"] in (a, b) else "non_reference",
            role="heldout" if tuple(sorted((a, b))) in held else "train",
        )
        for a, b in itertools.combinations(atomic + [data["reference"]["id"]], 2)
    ]
    B = []
    for (b, fr), sid in sorted(singleton.items()):
        B.append(edge("B", "task", base[b], sid, "singleton_anchor", base=b))
    bridges = [
        edge("B", "task", base[a], base[b], "baseline_bridge", base="cross_base")
        for a, b in itertools.combinations(sorted(base), 2)
    ]
    B += bridges
    for b in sorted(base):
        ids = sorted(sid for (bb, fr), sid in singleton.items() if bb == b)
        random.Random(int(digest([seed, b, "cycle"])[:12], 16)).shuffle(ids)
        B.extend(
            edge("B", "task", a, c, "singleton_cycle", base=b)
            for a, c in zip(ids, ids[1:] + ids[:1])
        )
    D = []
    for t in tasks:
        if t["n_features"] < 2:
            continue
        D.append(
            edge(
                "D",
                "task",
                t["id"],
                base[t["base"]],
                "anchor",
                base=t["base"],
                focal=t["id"],
            )
        )
        for k in range(t["n_features"]):
            subset = tuple(tuple(x) for i, x in enumerate(t["active"]) if i != k)
            D.append(
                edge(
                    "D",
                    "task",
                    t["id"],
                    lookup[(t["base"], subset)],
                    "deletion",
                    base=t["base"],
                    focal=t["id"],
                )
            )
    for old in B:
        if old["edge_class"] != "singleton_cycle":
            D.append(
                edge(
                    "D",
                    "task",
                    old["i"],
                    old["j"],
                    "drift",
                    base=old["base"],
                    repeats_edge_stage_id=old["edge_stage_id"],
                )
            )
    features = {f["id"]: f for f in data["primitives"]["features"]}
    for b in sorted(base):
        composed = sorted(
            [t for t in tasks if t["base"] == b and t["n_features"] >= 2],
            key=lambda t: t["id"],
        )
        singles = sorted([(fr, sid) for (bb, fr), sid in singleton.items() if bb == b])
        rng = random.Random(int(digest([seed, b, "balanced_holdout"])[:12], 16))
        rng.shuffle(composed)
        rng.shuffle(singles)
        # 621 slots:45 singleton nodes used9 times,27 used8. Match only outside dimensions.
        slots = [j for j in range(72) for _ in range(9 if j < 45 else 8)]
        rng.shuffle(slots)
        rows = []
        cols = []
        for k, t in enumerate(composed):
            excluded = {features[f]["dimension"] for f, r in t["active"]}
            eligible = [
                c
                for c, j in enumerate(slots)
                if features[singles[j][0][0]]["dimension"] not in excluded
            ]
            rows.extend([k] * len(eligible))
            cols.extend(eligible)
        matrix = csr_matrix(
            (np.ones(len(rows), np.int8), (rows, cols)), shape=(621, 621)
        )
        match = maximum_bipartite_matching(matrix, perm_type="column")
        if np.any(match < 0):
            raise ValueError(
                "Balanced external-dimension matching infeasible; researcher decision required"
            )
        for k, c in enumerate(match):
            t = composed[k]
            sid = singles[slots[c]][1]
            D.append(
                edge(
                    "D",
                    "task",
                    t["id"],
                    sid,
                    "heldout",
                    role="heldout",
                    base=b,
                    focal=t["id"],
                    comparison_singleton=sid,
                )
            )
    return {
        s: sorted(rows, key=lambda r: r["edge_stage_id"])
        for s, rows in [("A", A), ("B", B), ("D", D)]
    }


def schedules(graph, repeats=10, seed=42):
    for stage, role in [
        ("A", "train"),
        ("A", "heldout"),
        ("B", "train"),
        ("D", "train"),
        ("D", "heldout"),
    ]:
        block = [e for e in graph[stage] if e["role"] == role]
        indices = list(range(len(block) * 2 * repeats))
        random.Random(int(digest([seed, stage, role])[:12], 16)).shuffle(indices)
        for index in indices:
            ei, local = divmod(index, 2 * repeats)
            order, rep = divmod(local, repeats)
            e = block[ei]
            z = 1 if order == 0 else -1
            yield dict(
                trial_id="trial_" + digest([e["edge_stage_id"], z, rep])[:24],
                edge_stage_id=e["edge_stage_id"],
                stage=stage,
                role=role,
                orientation=z,
                repetition=rep,
                i=e["i"],
                j=e["j"],
            )


def split_manifests(data, seed=42):
    tasks = data["tasks"]
    all_ids = {t["id"] for t in tasks}
    composed = [t for t in tasks if t["n_features"] >= 2]
    yield "singleton_only", "all", sorted(
        t["id"] for t in tasks if t["n_features"] <= 1
    ), sorted(t["id"] for t in composed), []
    groups = sorted({tuple(f for f, r in t["active"]) for t in composed})
    random.Random(seed).shuffle(groups)
    assignment = {g: i % 5 for i, g in enumerate(groups)}
    for fold in range(5):
        held = {g for g, v in assignment.items() if v == fold}
        held_pairs = [set(g) for g in held if len(g) == 2]
        test = {t["id"] for t in composed if tuple(f for f, r in t["active"]) in held}
        purge = {
            t["id"]
            for t in composed
            if t["id"] not in test
            and any(pair <= set(f for f, r in t["active"]) for pair in held_pairs)
        }
        yield "feature_set_purged", str(fold), sorted(all_ids - test - purge), sorted(
            test
        ), sorted(purge)
    for b in data["primitives"]["base_tasks"]:
        test = {t["id"] for t in tasks if t["base"] == b["id"]}
        yield "leave_base_zero_shot", b["id"], sorted(all_ids - test), sorted(test), []
    for feature in data["primitives"]["features"]:
        for realization in (1, 2, 3):
            test = {
                t["id"]
                for t in tasks
                if (feature["id"], realization) in map(tuple, t["active"])
            }
            yield "leave_feature_realization", feature["id"] + "_" + str(
                realization
            ), sorted(all_ids - test), sorted(test), []
    for triplet in data["primitives"]["triplets"]:
        test = {t["id"] for t in tasks if triplet["id"] in t["triplets"]}
        yield "leave_triplet_shared_ids_purged", triplet["id"], sorted(
            all_ids - test
        ), sorted(test), []
