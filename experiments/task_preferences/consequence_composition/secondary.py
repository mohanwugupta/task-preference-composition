"""Fold-specific edge exclusions prevent transductive utility-target leakage."""

from pathlib import Path
from collections import Counter
import numpy as np
from .common import freeze, digest
from .check import components
from .design import inventory, graphs, split_manifests


def edge_partition(edges, train, test, purged, singleton_only=False):
    train, test, purged = map(set, (train, test, purged))
    if train & test or train & purged or test & purged:
        raise ValueError("Split ID overlap")
    labels = np.zeros(len(edges), np.uint8)
    for k, e in enumerate(edges):
        pair = {e["i"], e["j"]}
        if pair & purged or not pair <= train | test:
            continue
        if e["role"] == "heldout":
            if pair & test:
                labels[k] = 3
        elif pair <= train:
            if not singleton_only or e["stage"] == "B":
                labels[k] = 1
        elif pair & test:
            labels[k] = 2
    return labels


def run(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    data = inventory()
    graph = graphs(data)
    edges = graph["B"] + graph["D"]
    freeze(root / "EDGE_INDEX.json", [dict(index=i, **e) for i, e in enumerate(edges)])
    reports = []
    arrays = {}
    for scheme, fold, train, test, purged in split_manifests(data):
        labels = edge_partition(
            edges, train, test, purged, singleton_only=scheme == "singleton_only"
        )
        name = scheme + "__" + fold
        arrays[name] = labels
        selected = [e for e, label in zip(edges, labels) if label == 1]
        nc = components(train, selected)
        degree = Counter(x for e in selected for x in (e["i"], e["j"]))
        reports.append(
            dict(
                scheme=scheme,
                fold=fold,
                training_nodes=len(train),
                training_components=nc,
                training_nodes_without_edges=sum(x not in degree for x in train),
                edge_counts=dict(Counter(map(int, labels))),
                split_sha256=digest([train, test, purged]),
                status=(
                    "connected but requires training-only target fit"
                    if nc == 1 and all(x in degree for x in train)
                    else "disconnected/unmeasured: utility gauges/zero-shot analysis require researcher decision; no silent global-fit labels"
                ),
            )
        )
    np.savez_compressed(root / "EDGE_PARTITIONS.npz", **arrays)
    freeze(
        root / "SECONDARY_GRAPH_REPORT.json",
        dict(
            folds=reports,
            encoding={
                "0": "excluded/purged/future control",
                "1": "fit allowed: both endpoints training, observed non-reserved roles only",
                "2": "task-generalization evaluation: at least one held task, no purged endpoint; do not use in utility-target fit",
                "3": "independently reserved global D validation; acquire only after secondary prediction seals",
            },
            warning="Never fit utilities once on all D responses then claim held-task generalization from those globally coupled labels. Refit target construction using fold1 edges and only permitted anchors, or score frozen pair predictions directly. Components without a shared allowed reference cannot be aligned using held-out responses. Labels describe graph support, not approved use of future D responses in the primary StageB-only analysis.",
            api_calls=0,
        ),
    )
