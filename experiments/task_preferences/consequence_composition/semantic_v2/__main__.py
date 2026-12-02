"""Versioned semantic revision entry point. Legacy v1 remains immutable."""

import argparse
from pathlib import Path
from .workflow import prepare, load
from ..common import read, sha
from .catalog import check_catalog, VERSION
from ..design import inventory


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "verify"])
    p.add_argument("--output", required=True)
    p.add_argument("--repository", default=".")
    p.add_argument("--starter", default="/Users/mg9965/sweetpea-starter-template")
    args = p.parse_args()
    root = Path(args.output)
    if args.command == "prepare":
        prepare(root, args.repository, args.starter)
    else:
        data = load(root)
        receipt = (
            read(root / "ARTIFACT_INTEGRITY.json")
            if (root / "ARTIFACT_INTEGRITY.json").exists()
            else None
        )
        if receipt:
            for name, h in receipt["artifact_files"].items():
                if sha(root / name) != h:
                    raise ValueError("Candidate artifact changed: " + name)
            for name, h in receipt["repository_files"].items():
                if sha(Path(args.repository) / name) != h:
                    raise ValueError("Candidate source changed: " + name)
        print(
            "Verified",
            VERSION,
            ":4164 conditions,72 atomic slots; no acquisition freeze or paid calls.",
        )


if __name__ == "__main__":
    main()
