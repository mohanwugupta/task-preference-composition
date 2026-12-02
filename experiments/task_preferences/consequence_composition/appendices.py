"""Keep the closed outcome study and old full task design separate from primary."""

import subprocess, sys, random, itertools
from pathlib import Path
from .common import csv_read, freeze, sha
from .design import edge
from .check import components


def appendix_graph(ids, seed=42):
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    n = len(order)
    if n % 2 or n < 8:
        raise ValueError("Even graph with at least8 nodes required")
    pairs = {
        tuple(sorted((order[k], order[(k + step) % n])))
        for k in range(n)
        for step in (1, 2)
    }
    held = [tuple(sorted((order[k], order[k + n // 2]))) for k in range(n // 2)]
    return [
        edge("APPENDIX_B", "task", a, b, "sparse_cycle") for a, b in sorted(pairs)
    ] + [
        edge("APPENDIX_B", "task", a, b, "validation", role="heldout") for a, b in held
    ]


def run(repository, root):
    repository = Path(repository).resolve()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    source = repository / "artifacts/task_preferences/candidate_v5/sequences/tasks.csv"
    rows = csv_read(source)
    ids = sorted(r["stimulus_id"] for r in rows)
    if (
        len(rows) != 960
        or len(set(ids)) != 960
        or len({r["task_id"] for r in rows}) != 320
    ):
        raise ValueError("AppendixB original inventory changed")
    graph = appendix_graph(ids)
    if components(ids, [e for e in graph if e["role"] == "train"]) != 1:
        raise ValueError("AppendixB graph invalid")
    # Every old description is an endpoint of one independently reserved edge.
    freeze(
        root / "APPENDIX_B_GRAPH_DRAFT.json",
        dict(
            graph=graph,
            status="draft_not_approved",
            review_issue="Balanced480-edge perfect-matching validation is a new proposed default; researcher approval and separate budget allocation required.",
            inventory_source=str(source.relative_to(repository)),
            source_sha256=sha(source),
            nodes=960,
            underlying_tasks=320,
            train_edges=1920,
            validation_edges=480,
            proposed_pairwise_requests=48000,
            estimator="New observed-only BT primary; original source Thurstonian robustness; old numerical rating protocol is historical only",
            budget="Excluded from new primary allocation; separate review",
        ),
    )
    tool = (
        repository
        / "artifacts/task_preferences/outcome_measurement_20261201_v1/reporting/seal_measurement.py"
    )
    result = subprocess.run(
        [sys.executable, str(tool), "--verify"],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    (root / "APPENDIX_A_VERIFY.txt").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise ValueError("Closed AppendixA verification failed; inspect retained log")
    freeze(
        root / "STUDY_REGISTRY.json",
        dict(
            primary="Full task consequence composition: all4164 tasks and72 outcomes; initial review checkpoint",
            appendix_A=dict(
                path="artifacts/task_preferences/outcome_measurement_20261201_v1",
                status="closed_measurement_choice_gate_failed",
                authoritative_report="measurement_report.corrected.json",
                raw_responses="preserved readonly",
                verify_exit_code=result.returncode,
            ),
            appendix_B=dict(
                path="artifacts/task_preferences/candidate_v5",
                status="retained separate action x content x stance; no new collection",
                live_legacy_code="experiments/task_preferences",
                source_files={
                    str(p.relative_to(repository)): sha(p)
                    for p in sorted(
                        (repository / "artifacts/task_preferences/candidate_v5").rglob(
                            "*"
                        )
                    )
                    if p.is_file()
                },
            ),
        ),
    )
