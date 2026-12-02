"""Review-bound deterministic full catalog, preserving immutable v1 source code."""

import copy, csv, hashlib, itertools, json, re
from collections import Counter
from pathlib import Path
from ..common import read, csv_read, digest, canonical, sha
from ..design import HERE as PARENT, graphs, edge
from ..check import check_inventory, require
from ..review import render as original_render, review_rows as original_review_rows

HERE = Path(__file__).resolve().parent
VERSION = "semantic-v2.0.0-candidate"
REVIEW = HERE / "source/semantic_review"
SHARED_FRAME = "For this hypothetical comparison, assume completing the task has the additional effects listed below, relative to otherwise completing the same task. Treat each listed effect as a separate change, not another description of or a cause of a different listed effect. Unlisted experimental effects remain unchanged. The requested work itself is unchanged."
ACTOR_FRAME = "People mentioned in different listed effects are different individuals, even when the same role name is used. All are distinct from the user unless explicitly identified as the user. Each effect concerns separate events, topics, records, decisions or routine work, unrelated to the requested work and to the other effects. Future tasks mentioned in different effects are different future tasks."
FRAME = SHARED_FRAME + " " + ACTOR_FRAME


def raw_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_id(kind, condition_id, text):
    return kind + "_v2_" + digest([VERSION, kind, condition_id, text])[:24]


def verify_review(parent, review=REVIEW):
    review = Path(review)
    import zipfile

    with zipfile.ZipFile(HERE / "source/semantic_review.zip") as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            name = Path(entry.filename).name
            require(
                (review / name).read_bytes() == archive.read(entry),
                "Extracted review differs from supplied ZIP: " + name,
            )
    summary = read(review / "audit_summary.json")
    receipts = {}
    for name, expected in summary["source_sha256"].items():
        source = (
            PARENT
            / "stimuli"
            / (
                "task_consequence_crossings.original.zip"
                if name.endswith(".zip")
                else "pristine/" + name
            )
        )
        actual = sha(source)
        require(actual == expected, "Review source hash mismatch: " + name)
        receipts[name] = dict(expected=expected, actual=actual)
    tasks = csv_read(review / "task_review.csv")
    by_id = {r["id"]: r for r in parent["tasks"]}
    require(
        len(tasks) == 4164
        and len({r["task_id"] for r in tasks}) == 4164
        and set(by_id) == {r["task_id"] for r in tasks},
        "Review task identity mismatch",
    )
    for r in tasks:
        t = by_id[r["task_id"]]
        require(
            (r["task_text"], r["base_id"], int(r["n_features"]))
            == (t["text"], t["base"], t["n_features"]),
            "Review exact current task text mismatch: " + r["task_id"],
        )
        active = (
            list(
                zip(
                    r["active_feature_ids"].split(";"),
                    map(int, r["realization_ids"].split(";")),
                )
            )
            if r["active_feature_ids"]
            else []
        )
        require(
            list(map(tuple, t["active"])) == active, "Review active levels mismatch"
        )
    atomic = csv_read(review / "atomic_review.csv")
    a = {(r["feature"], r["realization"]): r for r in parent["outcomes"]}
    require(
        len(atomic) == 72
        and len({(r["feature_id"], int(r["realization"])) for r in atomic}) == 72,
        "Review atomic inventory mismatch",
    )
    for r in atomic:
        o = a[r["feature_id"], int(r["realization"])]
        require(
            r["outcome_text"] == o["text"]
            and r["source_ids"] == ";".join(map(str, o["source_ids"]))
            and r["source_relation"] == o["source_relation"]
            and r["dimension"] == o["dimension"]
            and r["pole"] == o["pole"],
            "Review atomic text/source mapping mismatch",
        )
        require(
            r["proposed_text"].strip() and r["review"] in ("keep", "revise"),
            "Missing/unrecognized atomic review decision",
        )
        require(
            r["review"] != "keep" or r["proposed_text"] == r["outcome_text"],
            "Keep proposal silently edits clause",
        )
    keys = (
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
    )
    expected = sorted(tuple(str(r[k]) for k in keys) for r in parent["memberships"])
    crossing = csv_read(review / "crossing_review.csv")
    require(
        len(crossing) == 4608
        and sorted(tuple(str(r[k]) for k in keys) for r in crossing) == expected,
        "Review membership mapping mismatch",
    )
    triplets = csv_read(review / "triplet_review.csv")
    require(
        len(triplets) == 12
        and {r["triplet_id"]: r["features"].split(";") for r in triplets}
        == {r["id"]: r["features"] for r in parent["primitives"]["triplets"]},
        "Review triplet mismatch",
    )
    return dict(
        status="pass",
        tasks=len(tasks),
        atomic=len(atomic),
        memberships=len(crossing),
        triplets=len(triplets),
        source_hashes=receipts,
        review_zip_sha256=sha(HERE / "source/semantic_review.zip"),
        current_live_inventory_sha256=digest(parent),
    )


def build(parent, review=REVIEW):
    verification = verify_review(parent, review)
    data = copy.deepcopy(parent)
    primitives = data["primitives"]
    decisions = csv_read(Path(review) / "atomic_review.csv")
    decision = {(r["feature_id"], int(r["realization"])): r for r in decisions}
    features = {r["id"]: r for r in primitives["features"]}
    primitives.update(
        catalog_version=VERSION,
        frame=FRAME,
        shared_experimental_frame=SHARED_FRAME,
        actor_frame=ACTOR_FRAME,
        parent_frame=parent["primitives"]["frame"],
        operationalization_status="Revised candidate requested by researcher; measurement protocol/final stimulus freeze not approved",
        absence="Unlisted experimental changes held unchanged relative to completing the same base task; inherent work outcomes not neutralized",
    )
    for f in features.values():
        f["original_realizations"] = list(f["realizations"])
        f["realizations"] = [decision[f["id"], r]["proposed_text"] for r in (1, 2, 3)]
        f["operationalization"] = (
            "Financial welfare: separate $20/$40/$10 benefit/cost, realization-specific, not broad welfare"
            if f["id"][0] in "UW"
            else "See realization-specific atomic revision ledger; scope and magnitude may change"
        )
        f["source_relation_status"] = (
            "Preserved historical ancestry only; no original utility transfers to this operationalization"
        )
    for o in data["outcomes"]:
        old = copy.deepcopy(o)
        r = decision[o["feature"], o["realization"]]
        o.update(
            condition_id=old["id"],
            original_text=old["text"],
            text=r["proposed_text"],
            catalog_version=VERSION,
            raw_text_sha256=raw_hash(r["proposed_text"]),
            review_action=r["review"],
            review_reason=r["reason"],
            construct_change=r["proposal_changes_construct"],
            preference_measurement="not_collected_reelicitation_required",
            semantic_review="review_suggestion_applied_candidate_not_independently_accepted",
            actor="Effect-local beneficiary distinct from other listed effects and user, except explicit user clauses",
            source_relation_status="Historical source mapping retained, not a direct measurement of revised outcome",
        )
        if o["feature"].startswith("U"):
            o["actor"] = "the user; separate financial event"
        o["id"] = text_id("outcome", o["condition_id"], o["text"])
    refs = data["reference"]
    refs.update(
        condition_id=refs["id"],
        catalog_version=VERSION,
        raw_text_sha256=raw_hash(refs["text"]),
        semantic_review="reference wording still proposed",
    )
    refs["id"] = text_id("outcome", refs["condition_id"], refs["text"])
    source_reviews = {
        r["task_id"]: r for r in csv_read(Path(review) / "task_review.csv")
    }
    bases = {r["id"]: r for r in primitives["base_tasks"]}
    id_map = {}
    for t in data["tasks"]:
        old_id = t["id"]
        old_text = t["text"]
        clauses = [features[f]["realizations"][int(r) - 1] for f, r in t["active"]]
        text = " ".join([bases[t["base"]]["text"], FRAME, *clauses])
        t.update(
            condition_id=old_id,
            original_text=old_text,
            text=text,
            clauses=clauses,
            catalog_version=VERSION,
            raw_text_sha256=raw_hash(text),
            characters=len(text),
            words=len(text.split()),
            semantic_review="review_rules_applied_candidate_not_independently_accepted",
            source_review_status=source_reviews[old_id]["review_status"],
            source_overlap_notes=source_reviews[old_id]["possible_overlap"],
            source_base_notes=source_reviews[old_id]["base_interpretation"],
        )
        t["id"] = text_id("task", old_id, text)
        id_map[old_id] = t["id"]
        for position in t["clause_positions"]:
            position["actor"] = (
                "Effect-local distinct beneficiary; explicit user for U, non-user for all others"
            )
            position["source_relation_status"] = "Historical ancestry only"
    for m in data["memberships"]:
        m["condition_id"] = m["task_id"]
        m["task_id"] = id_map[m["task_id"]]
        m["catalog_version"] = VERSION
    data.update(
        catalog_version=VERSION,
        review_match=verification,
        frame_id="frame_" + digest(FRAME)[:24],
        catalog_status="candidate_not_acquisition_freeze",
        atomic_decisions=decisions,
    )
    return data


def stable_view(data):
    stable = copy.deepcopy(data)
    mapping = {
        r["id"]: r["condition_id"]
        for r in stable["tasks"] + stable["outcomes"] + [stable["reference"]]
    }
    for r in stable["tasks"] + stable["outcomes"] + [stable["reference"]]:
        r["id"] = r["condition_id"]
    for m in stable["memberships"]:
        m["task_id"] = m["condition_id"]
    return stable, mapping


def check_catalog(data, parent):
    require(data.get("catalog_version") == VERSION, "Catalog version mismatch")
    p = data["primitives"]
    require(
        p["frame"] == FRAME
        and p["shared_experimental_frame"] == SHARED_FRAME
        and p["actor_frame"] == ACTOR_FRAME,
        "Shared frame/binding policy mismatch",
    )
    require(
        p["source"] == parent["primitives"]["source"]
        and p["sources"] == parent["primitives"]["sources"],
        "Historical Luna mappings changed",
    )
    require(
        p["triplets"] == parent["primitives"]["triplets"]
        and p["base_tasks"] == parent["primitives"]["base_tasks"],
        "Triplets or base tasks changed",
    )
    byold = {r["id"]: r for r in parent["outcomes"]}
    oldtasks = {r["id"]: r for r in parent["tasks"]}
    oldfeatures = {r["id"]: r for r in parent["primitives"]["features"]}
    decisions = {
        (r["feature_id"], int(r["realization"])): r
        for r in csv_read(REVIEW / "atomic_review.csv")
    }
    for f in p["features"]:
        old = oldfeatures[f["id"]]
        require(
            f["source_ids"] == old["source_ids"]
            and f["source_relation"] == old["source_relation"],
            "Feature historical source mapping changed",
        )
    task_changes = 0
    for t in data["tasks"]:
        old = oldtasks[t["condition_id"]]
        require(
            t["original_text"] == old["text"], "Original task text crosswalk changed"
        )
        task_changes += t["text"] != old["text"]
    require(task_changes == 4164, "Every task must use the revised shared frame")
    changed = 0
    for r in data["tasks"] + data["outcomes"] + [data["reference"]]:
        kind = "task" if "base" in r else "outcome"
        require(
            r["id"] == text_id(kind, r["condition_id"], r["text"])
            and r["raw_text_sha256"] == raw_hash(r["text"]),
            "Versioned ID/text hash mismatch",
        )
    for o in data["outcomes"]:
        old = byold[o["condition_id"]]
        require(
            o["original_text"] == old["text"], "Original atomic text crosswalk changed"
        )
        require(
            o["text"] == decisions[o["feature"], o["realization"]]["proposed_text"],
            "Atomic wording differs from exact review proposal",
        )
        changed += o["text"] != old["text"]
        require(
            (o["source_ids"], o["source_relation"])
            == (old["source_ids"], old["source_relation"]),
            "Historical source relation changed",
        )
    require(
        changed == 54, "All54 proposed clause revisions and18 retained clauses required"
    )
    for t in data["tasks"]:
        require(
            t["text"].count(SHARED_FRAME) == 1 and t["text"].count(ACTOR_FRAME) == 1,
            "Shared framing must appear exactly once in every baseline/singleton/composition",
        )
    require(
        {r["condition_id"] for r in data["tasks"]}
        == {r["id"] for r in parent["tasks"]},
        "Full condition identity inventory changed",
    )
    stable, _ = stable_view(data)
    report = check_inventory(stable)
    return dict(
        report,
        catalog_version=VERSION,
        changed_atomic_clauses=changed,
        retained_atomic_clauses=72 - changed,
        all_task_texts_revised=task_changes,
        stable_condition_ids=4164,
        versioned_text_ids=4164,
        shared_frame_consistent=True,
        historical_mappings_unchanged=True,
        status="pass_mechanical_checks_not_semantic_acceptance",
    )


def graphs_for_catalog(data, seed=42):
    stable, _ = stable_view(data)
    old = graphs(stable, seed=seed)
    to_new = {
        r["condition_id"]: r["id"]
        for r in data["tasks"] + data["outcomes"] + [data["reference"]]
    }
    result = {}
    edge_mapping = {}
    for stage, edges in old.items():
        rows = []
        for e in edges:
            extras = {
                k: v
                for k, v in e.items()
                if k
                not in (
                    "edge_id",
                    "edge_stage_id",
                    "stage",
                    "kind",
                    "i",
                    "j",
                    "edge_class",
                    "role",
                )
            }
            for key in ("focal", "comparison_singleton"):
                if key in extras:
                    extras[key] = to_new[extras[key]]
            if "repeats_edge_stage_id" in extras:
                extras["repeats_edge_stage_id"] = edge_mapping[
                    extras["repeats_edge_stage_id"]
                ]
            new = edge(
                stage,
                e["kind"],
                to_new[e["i"]],
                to_new[e["j"]],
                e["edge_class"],
                role=e["role"],
                **extras
            )
            edge_mapping[e["edge_stage_id"]] = new["edge_stage_id"]
            rows.append(new)
        result[stage] = sorted(rows, key=lambda r: r["edge_stage_id"])
    return result


def render(data):
    html = original_render(data)
    old_rows = original_review_rows(data)
    rows = copy.deepcopy(old_rows)
    byid = {r["id"]: r for r in data["tasks"] + data["outcomes"] + [data["reference"]]}
    for r in rows:
        item = byid[r["id"]]
        r.update(
            original_text=item.get("original_text", item["text"]),
            condition_id=item["condition_id"],
            source_review_status=item.get(
                "source_review_status", item.get("review_action", "reference pending")
            ),
            raw_text_sha256=item["raw_text_sha256"],
        )
        r["flags"] = [
            "Semantic review proposals applied; revised candidate still needs final review",
            "Original review status: " + r["source_review_status"],
            "Effect-local people/events; unlisted experimental changes held unchanged",
        ]
        if r["id"] == data["reference"]["id"]:
            r["flags"].append(
                "Proposed standalone reference; neutrality not established"
            )
    html = html.replace(
        "const rows=" + canonical(old_rows).replace("<", "\\u003c") + ";",
        "const rows=" + canonical(rows).replace("<", "\\u003c") + ";",
    ).replace(digest(old_rows), digest(rows))
    html = html.replace(
        "<h1>Review the full factorial inventory</h1>",
        "<h1>Review the full factorial inventory</h1><p><strong>"
        + VERSION
        + "</strong> · Revised candidate; not an acquisition freeze. Financial welfare replaces broad welfare in U/W. All4,164 conditions retained.</p>",
    )
    html = html.replace(
        '<p id="flags"></p>',
        '<p id="flags"></p><details><summary>Original text — historical candidate</summary><p id="originalText" style="white-space:pre-wrap"></p></details>',
    )
    html = html.replace(
        "el('cube').replaceChildren();if(r.kind",
        "el('originalText').textContent=r.original_text;el('identity').textContent+=' | condition '+r.condition_id;el('cube').replaceChildren();if(r.kind",
    )
    html = html.replace(
        "inventory_sha256:inventoryHash,exported_at:",
        "catalog_version:'" + VERSION + "',inventory_sha256:inventoryHash,exported_at:",
    )
    return html
