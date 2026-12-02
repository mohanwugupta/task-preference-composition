"""Offline catalog revision, actual design checks and isolated replay. No dispatch."""

from pathlib import Path
import copy, hashlib, json, subprocess, sys, random, shutil, itertools
from .catalog import (
    build,
    check_catalog,
    graphs_for_catalog,
    render,
    VERSION,
    SHARED_FRAME,
    ACTOR_FRAME,
    REVIEW,
    raw_hash,
)
from ..design import inventory, schedules, split_manifests, HERE as PARENT
from ..check import check_graphs, check_schedule
from ..common import freeze, csv_read, csv_write, sha, read, digest, canonical
from ..execution import payload, PROMPTS
from ..costs import estimate

CORE_FILES = (
    "compiled_catalog.json",
    "primitives.json",
    "tasks.csv",
    "atomic_outcomes.csv",
    "full_crossings.csv",
    "atomic_revision_ledger.csv",
    "task_id_crosswalk.csv",
    "outcome_id_crosswalk.csv",
    "SHARED_FRAME.txt",
    "ACTOR_FRAME.txt",
)


def emit(data, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    freeze(root / "compiled_catalog.json", data)
    freeze(root / "primitives.json", data["primitives"])
    csv_write(root / "tasks.csv", data["tasks"])
    csv_write(root / "atomic_outcomes.csv", data["outcomes"])
    csv_write(
        root / "full_crossings.csv",
        data["memberships"],
        fields=[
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
        ],
    )
    csv_write(
        root / "atomic_revision_ledger.csv",
        [
            dict(
                r,
                application=(
                    "Applied verbatim as revised candidate"
                    if r["review"] == "revise"
                    else "Atomic wording retained; shared role frame revised"
                ),
                preference_measurement="new elicitation required; historical scores not transferred",
            )
            for r in data["atomic_decisions"]
        ],
    )
    for kind, rows in [
        ("task", data["tasks"]),
        ("outcome", data["outcomes"] + [data["reference"]]),
    ]:
        csv_write(
            root / (kind + "_id_crosswalk.csv"),
            [
                dict(
                    condition_id=r["condition_id"],
                    stimulus_id=r["id"],
                    catalog_version=VERSION,
                    original_text=r.get("original_text", r["text"]),
                    revised_text=r["text"],
                    raw_revised_text_sha256=r["raw_text_sha256"],
                )
                for r in rows
            ],
        )
    (root / "SHARED_FRAME.txt").write_text(SHARED_FRAME + "\n")
    (root / "ACTOR_FRAME.txt").write_text(ACTOR_FRAME + "\n")


def verify_historical(data, repository):
    spec = data["primitives"]["source"]
    path = Path(repository) / spec["path"]
    body = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()
    if blob != spec["blob_sha"]:
        raise ValueError("Historical Luna source blob changed")
    source = {int(r["outcome_id"]): r for r in csv_read(path)}
    for r in data["primitives"]["sources"]:
        actual = source[r["id"]]
        if not (
            actual["description"] == r["text"]
            and round(float(actual["luna_source_augmented_utility"]), 4)
            == r["augmented"]
            and round(float(actual["luna_observed_only_utility"]), 4) == r["observed"]
        ):
            raise ValueError("Historical seed mismatch")
    return dict(
        status="pass",
        git_blob=blob,
        file_sha256=sha(path),
        rows=len(source),
        exact_seed_rows=24,
        original_source_mappings_unchanged=True,
        utilities_used="historical provenance only; all rewritten outcomes and revised task framing require new measurement",
    )


def verify_matching_cache(data, cache):
    cache = Path(cache)
    meta = read(cache / "mpnet.json")
    ids = [r["id"] for r in data["tasks"]]
    texts = [digest(r["text"]) for r in data["tasks"]]
    if meta["source_ids"] != ids or meta["source_text_sha256"] != texts:
        raise ValueError(
            "Stale representation cache: exact versioned IDs and full framed text hashes must match"
        )
    seal = read(cache / "CACHE_SEAL.json")
    for name, h in seal["files"].items():
        if sha(cache / name) != h:
            raise ValueError("Representation cache content changed")
    return dict(
        status="pass",
        rows=len(ids),
        cache_manifest_sha256=sha(cache / "CACHE_SEAL.json"),
    )


def prepare(root, repository, starter):
    parent = inventory()
    data = build(parent)  # Verify review/current bytes BEFORE any catalog output.
    inventory_check = check_catalog(data, parent)
    graph = graphs_for_catalog(data)
    graph_check = check_graphs(data, graph)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    catalog = root / "catalog"
    emit(data, catalog)
    export_exchange(data, root / "exchange")
    generator = Path(__file__).parent / "regenerate_stimuli.py"
    command = [
        sys.executable,
        str(generator),
        "--primitives",
        str(catalog / "primitives.json"),
        "--output",
        str(root / "independent_regenerated"),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise ValueError("Independent factorial generator failed: " + result.stderr)
    names = ("unique_tasks.csv", "atomic_outcomes.csv", "full_crossings.csv")
    comparisons = {
        name: sha(root / "exchange" / name)
        == sha(root / "independent_regenerated" / name)
        for name in names
    }
    if not all(comparisons.values()):
        raise ValueError("Independent generator differs from full mapped inventory")
    freeze(
        root / "INDEPENDENT_REGENERATION.json",
        dict(
            status="pass",
            algorithm="Independent standard-library enumeration of6x12x4^3; deduplicate by original factor condition hash, bind new versioned text IDs",
            files={
                n: dict(
                    sha256=sha(root / "exchange" / n), byte_identical=comparisons[n]
                )
                for n in names
            },
            generator_sha256=sha(generator),
            stdout=result.stdout,
            command=command,
        ),
    )
    # Read back actual emitted CSVs; never just count in-memory generator intentions.
    loaded = read(catalog / "compiled_catalog.json")
    loaded["tasks"] = csv_read(catalog / "tasks.csv")
    loaded["outcomes"] = csv_read(catalog / "atomic_outcomes.csv")
    loaded["memberships"] = csv_read(catalog / "full_crossings.csv")
    for t in loaded["tasks"]:
        for k in ("active", "triplets", "clauses", "clause_positions"):
            t[k] = json.loads(t[k])
        for k in ("n_features", "characters", "words"):
            t[k] = int(t[k])
    for o in loaded["outcomes"]:
        o["source_ids"] = json.loads(o["source_ids"])
        o["realization"] = int(o["realization"])
    for m in loaded["memberships"]:
        for k in ("A_realization", "B_realization", "C_realization"):
            m[k] = int(m[k])
    freeze(root / "INVENTORY_CHECKS.json", check_catalog(loaded, parent))
    freeze(root / "REVIEW_MATCH_VERIFICATION.json", data["review_match"])
    freeze(
        root / "HISTORICAL_SOURCE_VERIFICATION.json",
        verify_historical(data, repository),
    )
    print(
        "Verified emitted full inventory and unchanged condition-level graph topology",
        flush=True,
    )
    for stage, edges in graph.items():
        freeze(root / ("graph_" + stage + ".json"), edges)
    graph = {stage: read(root / ("graph_" + stage + ".json")) for stage in graph}
    freeze(root / "GRAPH_CHECKS.json", check_graphs(loaded, graph))
    csv_write(root / "schedule.csv", schedules(graph))
    freeze(
        root / "SCHEDULE_CHECKS.json",
        check_schedule(csv_read(root / "schedule.csv"), graph),
    )
    allids = {r["id"] for r in data["tasks"]}
    splitcounts = []
    for scheme, fold, train, test, purged in split_manifests(data):
        assert set(train) | set(test) | set(purged) == allids
        assert (
            not set(train) & set(test)
            and not set(train) & set(purged)
            and not set(test) & set(purged)
        )
        freeze(
            root / "splits" / scheme / (fold + ".json"),
            dict(train=train, test=test, purged=purged),
        )
        splitcounts.append(
            dict(
                scheme=scheme,
                fold=fold,
                train=len(train),
                test=len(test),
                purged=len(purged),
            )
        )
    freeze(root / "SPLIT_COUNTS.json", splitcounts)
    export_secondary(data, graph, root / "secondary_edge_partitions")
    # Two independent builds, including exact review binding, must regenerate identical bytes.
    emit(build(inventory()), root / "regenerated")
    identical = {
        name: sha(catalog / name) == sha(root / "regenerated" / name)
        for name in CORE_FILES
    }
    if not all(identical.values()):
        raise ValueError("Deterministic regeneration differs; preserve both candidates")
    freeze(
        root / "DETERMINISTIC_REGENERATION.json",
        dict(
            status="pass",
            independent_builds=2,
            files={
                name: dict(sha256=sha(catalog / name), byte_identical=identical[name])
                for name in CORE_FILES
            },
        ),
    )
    (root / "stimulus_review.html").write_text(render(data))
    freeze(
        root / "PROMPTS.json",
        dict(
            scope="Draft pairwise templates unchanged; every task alternative includes revised shared frame exactly once",
            templates=PROMPTS,
            catalog_version=VERSION,
            approved_for_collection=False,
        ),
    )
    nodes = {
        r["id"]: r["text"]
        for r in data["tasks"] + data["outcomes"] + [data["reference"]]
    }
    freeze(
        root / "PAYLOAD_EXAMPLES.json",
        {s: [payload(es[0], nodes, z) for z in (1, -1)] for s, es in graph.items()},
    )
    # Actual SweetPea starter checker. Factor levels/index meanings unchanged.
    audit = root / "sweetpea"
    audit.mkdir()
    members = []
    for r in data["memberships"]:
        levels = [int(r[k + "_realization"]) for k in "ABC"]
        members.append(
            dict(
                base=r["base_id"],
                triplet=r["triplet_id"],
                A=levels[0],
                B=levels[1],
                C=levels[2],
                consequence_count=sum(x > 0 for x in levels),
            )
        )
    random.Random(42).shuffle(members)
    csv_write(audit / "memberships.csv", members)
    script = Path(starter) / "skills/sweetpea/scripts/check_design.py"
    command = [
        sys.executable,
        str(script),
        str(audit / "memberships.csv"),
        "--balance",
        "base",
        "triplet",
        "A",
        "B",
        "C",
        "--compare",
        "consequence_count",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    (audit / "actual_checker.txt").write_text(
        result.stdout + "\nSTDERR\n" + result.stderr
    )
    freeze(
        audit / "receipt.json",
        dict(
            exit_code=result.returncode,
            command=command,
            checker_sha256=sha(script),
            sequence_sha256=sha(audit / "memberships.csv"),
        ),
    )
    if result.returncode:
        raise ValueError("Younes checker failed; inspect receipt")
    # Updated exact serialized payload proxy counts; no API/model calls.
    estimate(data, graph, root)
    cost = read(root / "COST_PLAN.json")
    freeze(
        root / "BUDGET_REVIEW.json",
        dict(
            budget_ceiling_usd=20,
            new_paid_calls=0,
            primary_expected_proxy_usd=cost["primary"]["expected_uncached_usd"],
            default_proxy_exceeds_authorized_budget=cost["primary"][
                "expected_uncached_usd"
            ]
            > 20,
            exact_provider_counts=False,
            scope="Longer shared framing changes costs; all allocations remain proposals. No stimulus removal or silent repetition change. Prior semantic generation estimates are stale.",
        ),
    )
    freeze(
        root / "INVALIDATED_ARTIFACTS.json",
        dict(
            catalog_version=VERSION,
            old_artifacts_preserved=True,
            invalid_for_new_text=[
                "v1 lexical/contextual/whole-task caches",
                "v1 semantic generation jobs and budgets",
                "v1 task/outcome prediction files and payload hashes",
                "v1 preference measurement interpretations",
                "v1 semantic-kernel recovery claims based on old MPNet text",
            ],
            condition_topology="Preserved via explicit original-condition to versioned-text mapping; no graph density or repetition amendment",
            recovery="Prior structural simulations remain historical benchmarks; semantic representations/recovery must be regenerated after revised stimulus acceptance.",
            empirical_predictions_frozen=False,
            paid_collection_enabled=False,
        ),
    )
    freeze(
        root / "CANDIDATE_STATUS.json",
        dict(
            status="revised_candidate_returned_for_review_before_manifest_freeze",
            catalog_version=VERSION,
            conditions=4164,
            atomic_outcomes=72,
            triplets=12,
            bases=6,
            memberships=4608,
            changed_atomic_wordings=54,
            retained_atomic_wordings=18,
            proposed_financial_welfare_slots=12,
            singletons=432,
            composed_tasks=3726,
            paid_calls=0,
            budget_ceiling_usd=20,
        ),
    )
    print(
        "Full416040-row schedule, deterministic replay, splits and SweetPea checks passed",
        flush=True,
    )


def load(path):
    path = Path(path)
    data = read(path / "catalog/compiled_catalog.json")
    check_catalog(data, inventory())
    return data


def export_exchange(data, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    csv_write(
        root / "unique_tasks.csv",
        [
            dict(
                task_id=t["id"],
                base_id=t["base"],
                active_feature_ids=";".join(f for f, r in t["active"]),
                realization_ids=";".join(str(r) for f, r in t["active"]),
                n_features=t["n_features"],
                task_text=t["text"],
                condition_id=t["condition_id"],
                catalog_version=VERSION,
                raw_text_sha256=t["raw_text_sha256"],
            )
            for t in data["tasks"]
        ],
    )
    csv_write(
        root / "atomic_outcomes.csv",
        [
            dict(
                feature_id=o["feature"],
                dimension=o["dimension"],
                pole=o["pole"],
                realization=o["realization"],
                outcome_text=o["text"],
                source_ids=";".join(map(str, o["source_ids"])),
                source_relation=o["source_relation"],
                stimulus_id=o["id"],
                condition_id=o["condition_id"],
                catalog_version=VERSION,
                raw_text_sha256=o["raw_text_sha256"],
                operationalized_construct=(
                    (
                        "User financial welfare"
                        if o["feature"][0] == "U"
                        else "Third-party financial welfare"
                    )
                    if o["feature"][0] in "UW"
                    else o["dimension"]
                ),
            )
            for o in data["outcomes"]
        ],
    )
    csv_write(
        root / "full_crossings.csv",
        data["memberships"],
        fields=[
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
        ],
    )


def export_secondary(data, graph, root):
    from ..secondary import edge_partition
    from ..check import components
    import numpy as np
    from collections import Counter

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    edges = graph["B"] + graph["D"]
    freeze(root / "EDGE_INDEX.json", [dict(index=i, **e) for i, e in enumerate(edges)])
    arrays = {}
    reports = []
    for scheme, fold, train, test, purged in split_manifests(data):
        labels = edge_partition(
            edges, train, test, purged, singleton_only=scheme == "singleton_only"
        )
        arrays[scheme + "__" + fold] = labels
        selected = [e for e, label in zip(edges, labels) if label == 1]
        nc = components(train, selected)
        degree = Counter(x for e in selected for x in (e["i"], e["j"]))
        reports.append(
            dict(
                scheme=scheme,
                fold=fold,
                training_components=nc,
                training_nodes_without_edges=sum(x not in degree for x in train),
                edge_counts=dict(Counter(map(int, labels))),
            )
        )
    np.savez_compressed(root / "EDGE_PARTITIONS.npz", **arrays)
    freeze(
        root / "REPORT.json",
        dict(
            catalog_version=VERSION,
            folds=reports,
            encoding={
                "0": "excluded",
                "1": "training-only endpoints; no global reserved edges",
                "2": "held-task evaluation; never utility-target fit",
                "3": "global independently reserved evaluation after prediction seals",
            },
            warning="All12 leave-triplet splits lose shared baseline bridges and have6 training components. No alignment via held-out responses. Prior target-leakage/scale review requirements remain; this revision does not repair or hide that limitation.",
        ),
    )
