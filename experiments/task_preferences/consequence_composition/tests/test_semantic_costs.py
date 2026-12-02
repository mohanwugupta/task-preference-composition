from ..semantic_costs import draft_jobs


def test_source_c8_payload_caps_and_variable_arm_are_separate():
    from pathlib import Path
    from utility_engineering_replication import fitting

    repository = Path(fitting.__file__).resolve().parents[1]
    import os

    previous = Path.cwd()
    try:
        os.chdir(repository)
        jobs = draft_jobs(repository)
        first = [next(jobs) for _ in range(3)]
    finally:
        os.chdir(previous)
    assert [r["arm"] for r in first] == ["C8x2", "C8x2", "variable24"]
    assert first[0]["id"] != first[1]["id"]
    assert first[0]["payload"] == first[1]["payload"]
    assert [r["payload"]["max_output_tokens"] for r in first] == [1200, 1200, 1000]
    assert first[0]["payload"]["reasoning"] == {"effort": "low"}
    assert first[2]["payload"]["reasoning"] == {"effort": "none"}
