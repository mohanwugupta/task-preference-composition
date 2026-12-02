"""python -m experiments.task_preferences.consequence_composition --help"""

import argparse, sys, subprocess, random, os
from pathlib import Path
from .design import inventory, graphs, schedules, split_manifests, HERE
from .check import check_inventory, check_graphs, check_schedule
from .common import freeze, csv_write, csv_read, sha


def prepare(root, repository, starter):
    from .audit import sources
    from .execution import PROMPTS, payload
    from .review import render, review_rows
    from .costs import estimate

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    data = inventory()
    graph = graphs(data)
    sources(repository, starter, root)
    freeze(root / "INVENTORY_CHECKS.json", check_inventory(data))
    freeze(root / "GRAPH_CHECKS.json", check_graphs(data, graph))
    freeze(root / "nodes.json", data["tasks"] + data["outcomes"] + [data["reference"]])
    csv_write(root / "tasks.csv", data["tasks"])
    csv_write(root / "atomic_outcomes.csv", data["outcomes"])
    csv_write(root / "memberships.csv", data["memberships"])
    for stage, edges in graph.items():
        freeze(root / f"graph_{stage}.json", edges)
    csv_write(root / "schedule.csv", schedules(graph))
    freeze(
        root / "SCHEDULE_CHECKS.json",
        check_schedule(csv_read(root / "schedule.csv"), graph),
    )
    print("Full emitted graph and416040-row schedule verified", flush=True)
    splits = []
    for scheme, fold, train, test, purged in split_manifests(data):
        freeze(
            root / "splits" / scheme / (fold + ".json"),
            dict(train=train, test=test, purged=purged),
        )
        splits.append(
            dict(
                scheme=scheme,
                fold=fold,
                train=len(train),
                test=len(test),
                purged=len(purged),
            )
        )
    freeze(root / "SPLIT_COUNTS.json", splits)
    freeze(
        root / "PROMPTS.json",
        dict(
            templates=PROMPTS,
            proposed_model="gpt-6-luna",
            scope="draft native Chat; exact cap and served model await approved preflight",
            approved=False,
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
    (root / "stimulus_review.html").write_text(render(data))
    freeze(
        root / "SEMANTIC_REVIEW_PENDING.json",
        dict(
            reviewed_by_human=0,
            total=4237,
            rows=review_rows(data),
            scope="Heuristic flags and interface only; no stimulus certified semantically valid.",
        ),
    )
    # Audit nuisance relationships with Younes's actual checker on full memberships.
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
            command=command,
            exit_code=result.returncode,
            checker_sha256=sha(script),
            sequence_sha256=sha(audit / "memberships.csv"),
        ),
    )
    if result.returncode:
        raise ValueError("SweetPea balance audit failed; inspect retained receipt")
    estimate(data, graph, root)
    freeze(
        root / "PREPARE_SEAL.json",
        dict(
            status="offline_initial_review_not_collection_approval",
            api_calls=0,
            files={
                str(p.relative_to(root)): sha(p)
                for p in sorted(root.rglob("*"))
                if p.is_file()
            },
        ),
    )
    print("Offline design prepared:", root, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "command",
        choices=[
            "prepare",
            "representations",
            "recover",
            "verify",
            "appendices",
            "smoke",
            "recover_A",
            "secondary",
        ],
    )
    p.add_argument("--output", required=True)
    p.add_argument("--repository", default=".")
    p.add_argument("--starter", default="/Users/mg9965/sweetpea-starter-template")
    p.add_argument("--vectors")
    p.add_argument("--draw")
    p.add_argument("--repetitions", type=int, default=100)
    args = p.parse_args()
    root = Path(args.output)
    if args.command == "prepare":
        prepare(root, args.repository, args.starter)
    elif args.command == "representations":
        from .representations import build

        build(inventory(), root, args.repository)
    elif args.command == "recover":
        import numpy as np
        from .recovery import run

        run(
            inventory(),
            graphs(inventory()),
            root,
            np.load(args.vectors, allow_pickle=False),
            repetitions=args.repetitions,
        )
    elif args.command == "appendices":
        from .appendices import run

        run(args.repository, root)
    elif args.command == "smoke":
        from .smoke import run

        if not args.vectors:
            raise ValueError(
                "--vectors must name the representation cache directory for smoke; --draw names synthetic B array"
            )
        run(root, args.vectors, args.draw)
    elif args.command == "secondary":
        from .secondary import run

        run(root)
    elif args.command == "recover_A":
        from .stage_a_recovery import run

        run(inventory(), graphs(inventory()), root, repetitions=args.repetitions)
    else:
        from .common import read

        if (root / "CHECKPOINT_SEAL.json").exists():
            seal = read(root / "CHECKPOINT_SEAL.json")
            bad = [
                "artifact/" + name
                for name, h in seal["artifact_files"].items()
                if sha(root / name) != h
            ]
            bad += [
                "code/" + name
                for name, h in seal["repository_files"].items()
                if sha(Path(args.repository) / name) != h
            ]
            if bad:
                raise ValueError("Checkpoint seal differs: " + str(bad))
            print(
                "Checkpoint verified:",
                len(seal["artifact_files"]),
                "artifact files;",
                len(seal["repository_files"]),
                "repository files; paid API calls0; budget ceiling20USD; protocol approval pending.",
            )
        else:
            seal = read(root / "PREPARE_SEAL.json")
            bad = [name for name, h in seal["files"].items() if sha(root / name) != h]
            if bad:
                raise ValueError("Seal differs: " + str(bad))
            print(
                "All prepared files match the immutable seal; no collection authorized."
            )


if __name__ == "__main__":
    main()
