"""Source and regenerated-byte verification; preserve unsuccessful candidates."""

import subprocess, tempfile, shutil, sys
from pathlib import Path
from .common import sha, freeze, csv_read
from .design import HERE


def git(repository, *args):
    return subprocess.check_output(
        ["git", "-C", str(repository), *args], text=True
    ).strip()


def sources(repository, starter, root):
    repository = Path(repository)
    starter = Path(starter)
    pristine = HERE / "stimuli/pristine"
    target = root / "regenerated"
    shutil.copytree(pristine, target)
    stdout = []
    for script in ("build_primitives.py", "generate.py"):
        result = subprocess.run(
            [sys.executable, script],
            cwd=target,
            capture_output=True,
            text=True,
            check=True,
        )
        stdout.append(dict(script=script, stdout=result.stdout, stderr=result.stderr))
    files = {
        p.name: dict(
            supplied_sha256=sha(p),
            regenerated_sha256=sha(target / p.name),
            byte_identical=p.read_bytes() == (target / p.name).read_bytes(),
        )
        for p in pristine.iterdir()
        if p.is_file()
    }
    if not all(x["byte_identical"] for x in files.values()):
        raise ValueError(
            "Supplied source regeneration changed; researcher review required"
        )
    import json

    primitives = json.loads((pristine / "primitives.json").read_text())
    path = repository / primitives["source"]["path"]
    blob = git(repository, "hash-object", str(path))
    if blob != primitives["source"]["blob_sha"]:
        raise ValueError("Historical source blob mismatch")
    historical = {int(r["outcome_id"]): r for r in csv_read(path)}
    seeds = []
    for r in primitives["sources"]:
        actual = historical[r["id"]]
        checks = dict(
            text=actual["description"] == r["text"],
            augmented=round(float(actual["luna_source_augmented_utility"]), 4)
            == r["augmented"],
            observed=round(float(actual["luna_observed_only_utility"]), 4)
            == r["observed"],
        )
        if not all(checks.values()):
            raise ValueError("Historical seed mismatch")
        seeds.append(
            dict(
                id=r["id"],
                checks=checks,
                description_sha256=actual["description_sha256"],
            )
        )
    reused = [
        "utility_engineering_replication/fitting.py",
        "utility_engineering_replication/upstream.py",
        "feature_space_pilot/utility_validation/method_appendix/modeling.py",
        "feature_space_pilot/utility_validation/method_appendix/semantic.py",
        "feature_space_pilot/utility_validation/embedding_pca/embeddings.py",
        "feature_space_pilot/token_accounting.py",
    ]
    prior = repository / "artifacts/task_preferences/outcome_measurement_20261201_v1"
    archive = (
        {
            str(p.relative_to(repository)): sha(p)
            for p in sorted(prior.rglob("*"))
            if p.is_file()
        }
        if prior.exists()
        else {}
    )
    return freeze(
        root / "SOURCE_AUDIT.json",
        dict(
            repository=str(repository),
            repository_head=git(repository, "rev-parse", "HEAD"),
            historical_source=dict(
                path=str(path.relative_to(repository)),
                git_blob=blob,
                sha256=sha(path),
                rows=len(historical),
            ),
            seeds=seeds,
            regeneration=files,
            generator_output=stdout,
            source_zip_sha256=sha(
                HERE / "stimuli/task_consequence_crossings.original.zip"
            ),
            prd_sha256=sha(HERE / "PRD.md"),
            reused_code={p: sha(repository / p) for p in reused},
            sweetpea=dict(
                repository=str(starter),
                commit=git(starter, "rev-parse", "HEAD"),
                files={
                    p: sha(starter / p)
                    for p in [
                        "AGENTS.md",
                        "skills/sweetpea/SKILL.md",
                        "skills/sweetpea/scripts/check_design.py",
                        "skills/sweetpea/scripts/limit.py",
                    ]
                },
                solver="Not required: plain factorial enumeration and shuffle as permitted by starter skill; checker still executed.",
            ),
            prior_appendix_A_readonly_files=archive,
            prior_appendix_A_file_count=len(archive),
            historical_scores_use="source lineage only; not new preferences, stimuli selection, generated features or model recovery directions",
            source_conflict="Original supplied DESIGN.md proposes pilot-based selection. Superseded by new PRD; preserve bytes, retain full inventory.",
        ),
    )
