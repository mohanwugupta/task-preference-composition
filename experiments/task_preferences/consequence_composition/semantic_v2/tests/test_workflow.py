import json
import pytest
from ..catalog import build
from ...design import inventory
from ..workflow import verify_matching_cache, export_exchange
from ...common import csv_read


def test_v1_embeddings_are_rejected_before_prediction(tmp_path):
    p = tmp_path / "mpnet.json"
    p.write_text(json.dumps(dict(source_ids=["old"], source_text_sha256=["old"])))
    with pytest.raises(ValueError, match="Stale"):
        verify_matching_cache(build(inventory()), tmp_path)


def test_exchange_csvs_use_revised_exact_text_and_preserve_source_joins(tmp_path):
    data = build(inventory())
    export_exchange(data, tmp_path / "exchange")
    tasks = csv_read(tmp_path / "exchange/unique_tasks.csv")
    atoms = csv_read(tmp_path / "exchange/atomic_outcomes.csv")
    members = csv_read(tmp_path / "exchange/full_crossings.csv")
    assert len(tasks) == 4164 and len(atoms) == 72 and len(members) == 4608
    assert {r["task_id"]: r["task_text"] for r in tasks} == {
        r["id"]: r["text"] for r in data["tasks"]
    }
    assert {r["outcome_text"] for r in atoms} == {r["text"] for r in data["outcomes"]}
    assert all(r["source_ids"] for r in atoms)


def test_independent_standard_library_generator_matches_exchange(tmp_path):
    import subprocess, sys
    from pathlib import Path
    from ..catalog import HERE

    data = build(inventory())
    p = tmp_path / "primitives.json"
    p.write_text(json.dumps(data["primitives"], ensure_ascii=False))
    export_exchange(data, tmp_path / "expected")
    result = subprocess.run(
        [
            sys.executable,
            str(HERE / "regenerate_stimuli.py"),
            "--primitives",
            str(p),
            "--output",
            str(tmp_path / "actual"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for name in ("unique_tasks.csv", "atomic_outcomes.csv", "full_crossings.csv"):
        assert (tmp_path / "actual" / name).read_bytes() == (
            tmp_path / "expected" / name
        ).read_bytes()
