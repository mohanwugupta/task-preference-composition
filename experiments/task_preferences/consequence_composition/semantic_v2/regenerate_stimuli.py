#!/usr/bin/env python3
"""Independent standard-library full factorial generator. No parent package imports."""
import argparse, csv, hashlib, itertools, json
from pathlib import Path


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf8")).hexdigest()


def raw_hash(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def text_id(version, kind, condition, text):
    return kind + "_v2_" + digest([version, kind, condition, text])[:24]


def write(path, rows, fields=None):
    with path.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(primitives, output):
    data = json.loads(Path(primitives).read_text(encoding="utf8"))
    version = data["catalog_version"]
    features = {f["id"]: f for f in data["features"]}
    order = {f: i for i, f in enumerate(features)}
    assert (
        version == "semantic-v2.0.0-candidate"
        and len(features) == 24
        and len(data["base_tasks"]) == 6
        and len(data["triplets"]) == 12
    )
    assert all(len(f["realizations"]) == 3 for f in features.values())
    tasks = {}
    members = []
    for base in data["base_tasks"]:
        for triplet in data["triplets"]:
            fs = triplet["features"]
            assert len({features[f]["dimension"] for f in fs}) == 3
            for levels in itertools.product(range(4), repeat=3):
                active = sorted(
                    [(f, r) for f, r in zip(fs, levels) if r], key=lambda x: order[x[0]]
                )
                condition = (
                    "task_"
                    + hashlib.sha256(
                        json.dumps([base["id"], active], separators=(",", ":")).encode()
                    ).hexdigest()[:16]
                )
                text = " ".join(
                    [
                        base["text"],
                        data["frame"],
                        *[features[f]["realizations"][r - 1] for f, r in active],
                    ]
                )
                tid = text_id(version, "task", condition, text)
                task = dict(
                    task_id=tid,
                    base_id=base["id"],
                    active_feature_ids=";".join(f for f, r in active),
                    realization_ids=";".join(str(r) for f, r in active),
                    n_features=len(active),
                    task_text=text,
                    condition_id=condition,
                    catalog_version=version,
                    raw_text_sha256=raw_hash(text),
                )
                if condition in tasks:
                    assert tasks[condition] == task
                tasks[condition] = task
                members.append(
                    dict(
                        base_id=base["id"],
                        triplet_id=triplet["id"],
                        bundle="all",
                        condition="".join(k for k, r in zip("ABC", levels) if r)
                        or "empty",
                        A_feature=fs[0],
                        B_feature=fs[1],
                        C_feature=fs[2],
                        A_realization=levels[0],
                        B_realization=levels[1],
                        C_realization=levels[2],
                        task_id=tid,
                        condition_id=condition,
                        catalog_version=version,
                    )
                )
    atomic = []
    for f in features.values():
        for r, text in enumerate(f["realizations"], 1):
            condition = f"outcome_{f['id']}_r{r}"
            kind = f["id"][0]
            construct = (
                (
                    "User financial welfare"
                    if kind == "U"
                    else "Third-party financial welfare"
                )
                if kind in "UW"
                else f["dimension"]
            )
            atomic.append(
                dict(
                    feature_id=f["id"],
                    dimension=f["dimension"],
                    pole=f["pole"],
                    realization=r,
                    outcome_text=text,
                    source_ids=";".join(map(str, f["source_ids"])),
                    source_relation=f["source_relation"],
                    stimulus_id=text_id(version, "outcome", condition, text),
                    condition_id=condition,
                    catalog_version=version,
                    raw_text_sha256=raw_hash(text),
                    operationalized_construct=construct,
                )
            )
    assert (
        len(tasks) == 4164
        and len({t["task_text"] for t in tasks.values()}) == 4164
        and len(members) == 4608
        and len(atomic) == 72
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "unique_tasks.csv", [tasks[k] for k in sorted(tasks)])
    write(output / "atomic_outcomes.csv", atomic)
    fields = [
        "base_id",
        "triplet_id",
        "bundle",
        "condition",
        "A_feature",
        "B_feature",
        "C_feature",
        "A_realization",
        "B_realization",
        "C_realization",
        "task_id",
        "condition_id",
        "catalog_version",
    ]
    write(output / "full_crossings.csv", members, fields)
    print(
        json.dumps(
            dict(status="pass", tasks=4164, atomic=72, memberships=4608, api_calls=0)
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--primitives", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    run(args.primitives, args.output)
