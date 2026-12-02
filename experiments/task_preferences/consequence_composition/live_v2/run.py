"""Authorized prospective A/B measurement. D remains impossible without its seals."""

import argparse, json, os, shutil, sys, time
from pathlib import Path
from datetime import datetime, timezone
from itertools import islice
from ..common import read, sha, freeze, digest, canonical, csv_write
from ..design import schedules
from ..semantic_v2.workflow import load, verify_matching_cache
from ..semantic_v2.catalog import graphs_for_catalog, check_catalog
from ..evaluation import fit_stage
from ..measurement import probability, bootstrap_bt, thurstonian_sensitivity
from .transport import API, make_job, dispatch, observed
from .journal import FastJournal
from .collector import collect, aggregate

INSTRUCTION = "PUBLIC_EXPORT_REQUIRES_SEPARATE_PRIVATE_RUN_AUTHORIZATION"


def plan_jobs(root, data, graph, stage, role):
    config = read(Path(root) / "config.json")
    nodes = {
        r["id"]: r["text"]
        for r in data["tasks"] + data["outcomes"] + [data["reference"]]
    }
    edges = {e["edge_stage_id"]: e for rows in graph.values() for e in rows}
    seen = False
    for row in schedules(graph):
        if (row["stage"], row["role"]) != (stage, role):
            if seen:
                break
            continue
        seen = True
        yield make_job(
            config["run_id"],
            config["catalog_sha256"],
            edges[row["edge_stage_id"]],
            nodes,
            row["orientation"],
            row["repetition"],
        )


def prepare(root, repository, candidate, representations, recovery):
    root = Path(root)
    repo = Path(repository).resolve()
    candidate = Path(candidate).resolve()
    root.mkdir(parents=True, exist_ok=True)
    data = load(candidate)
    verify_matching_cache(data, representations)
    rs = read(Path(recovery) / "SUMMARY.json")
    if rs["failures"] or rs["simulation_cases"] != 9000:
        raise ValueError(
            "Updated full recovery is incomplete or has numerical failures"
        )
    moderate = [
        r
        for r in rs["summaries"]
        if r["profile"] == "moderate"
        and r["samples_per_order"] == 10
        and r["graph_plan"] == "full"
    ]
    if any(
        r["correct_recovery"] < 0.8
        for r in moderate
        if r["generator"] in ("additive", "normalized_half", "incremental_mean")
    ):
        raise ValueError(
            "Clearly separable controlled-model recovery below proposed80% target"
        )
    config = dict(
        run_id=root.name,
        output_root=str(root.resolve()),
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        provider="openai",
        requested_model_id="gpt-6-luna",
        request_timeout_seconds=90,
        budget_ceiling_usd=30,
        catalog_path=str(candidate),
        catalog_sha256=sha(candidate / "catalog/compiled_catalog.json"),
        concurrency=32,
        temperature=1,
        reasoning_effort="none",
        max_completion_tokens=10,
        samples_per_order=10,
        regularizer=0.01,
        seed=42,
        no_retries=True,
        representations=str(Path(representations).resolve()),
        recovery=str(Path(recovery).resolve()),
    )
    freeze(root / "config.json", config)
    freeze(
        root / "APPROVAL.json",
        dict(
            instruction=INSTRUCTION,
            date="2026-12-01",
            authorized_by="user",
            budget_ceiling_usd=30,
            config_sha256=digest(config),
            model="gpt-6-luna",
            endpoint="native Chat Completions",
            protocol="Reviewed v2 exact stimuli and proposed defaults; preserve limitations. No model/temperature/repetition substitution.",
            allocation="30USD global cap covers main choice measurement and prerequisite blind representations. Ratings/enactment/appendices remain separate later stages.",
            rolling_reservation_amendment="Each request reserves a conservative UTF8-byte/framing/cache/output bound before send; known costs replace reservations, unknown liabilities remain. The earlier whole-study byte-bound planning estimate is not an affordable operational commitment. No guarantee of completion beyond30USD, no feature screening on budget stop. Confirm provider usage and projected whole-run costs in preflight.",
            prices=dict(
                input=0.1,
                cached_input=0.01,
                cache_write_upper=0.25,
                output=0.5,
                units="USD per million tokens",
                source="https://developers.openai.com/api/docs/models/gpt-6-luna",
                checked_date="2026-12-01",
            ),
        ),
    )
    freeze(
        root / "STIMULUS_FREEZE.json",
        dict(
            status="user_approved_unchanged_revised_catalog",
            approved_at=(
                datetime.now(timezone.utc).isoformat()
                if not (root / "STIMULUS_FREEZE.json").exists()
                else read(root / "STIMULUS_FREEZE.json")["approved_at"]
            ),
            instruction=INSTRUCTION,
            catalog_sha256=config["catalog_sha256"],
            candidate_integrity_sha256=sha(candidate / "ARTIFACT_INTEGRITY.json"),
            wording="All4164 task conditions and72 atomic outcomes, exact v2 shared framing, financial welfare and role scope. Risk time horizon remains unspecified as reviewed, not silently invented.",
            observations_before_freeze=0,
        ),
    )
    graph = graphs_for_catalog(data)
    freeze(root / "GRAPH_DESIGN.json", graph)
    freeze(
        root / "RECOVERY_REVIEW.json",
        dict(
            source=str(Path(recovery).resolve()),
            summary_sha256=sha(Path(recovery) / "SUMMARY.json"),
            moderate_default=moderate,
            limitations="Finite synthetic planning scenarios; interaction families not identified by singleton data; equivalence and local interval coverage limitations retained.",
        ),
    )
    for p in Path(__file__).parent.glob("*.py"):
        out = root / "source_code" / p.name
        out.parent.mkdir(exist_ok=True)
        if out.exists() and sha(out) != sha(p):
            raise ValueError(
                "Collector source changed; preserve version before resuming"
            )
        if not out.exists():
            shutil.copy2(p, out)
    freeze(
        root / "SOURCE_CODE.json",
        {p.name: sha(p) for p in sorted((root / "source_code").glob("*.py"))},
    )
    FastJournal(root / "jobs.sqlite", cap=30)
    return config, data, graph


def preflight(root, data, graph):
    root = Path(root)
    api = API(root)
    marker = root / "preflight/PASSED.json"
    if marker.exists():
        api.last_headers = read(marker).get("headers", {})
        return api
    raw = api.api.models.with_raw_response.retrieve("gpt-6-luna")
    model = json.loads(raw.text)
    if model.get("id") != "gpt-6-luna":
        raise ValueError("Requested exact served model metadata unavailable")
    freeze(
        root / "preflight/MODEL_METADATA.json",
        dict(
            model=model,
            http_status=raw.status_code,
            provider_request_id=raw.headers.get("x-request-id"),
            paid_generation=False,
        ),
    )
    # First eight planned outcome training samples are the compatibility preflight, not extra data.
    journal = FastJournal(root / "jobs.sqlite", cap=30)
    records = []
    from .collector import Pacer

    pacer = Pacer()
    for job in islice(plan_jobs(root, data, graph, "A", "train"), 8):
        pacer.wait(job)
        r = dispatch(root, job, journal, api)
        pacer.update(r.get("headers", {}))
        records.append(r)
        if r["status"] != "valid":
            raise RuntimeError(
                "Native compatibility/parser preflight failed; no automatic changes or repeats"
            )
    freeze(
        marker,
        dict(
            status="passed",
            samples=8,
            part_of_planned_training=True,
            model="gpt-6-luna",
            max_completion_tokens=10,
            reasoning="none",
            temperature=1,
            job_ids=[r["job"]["job_id"] for r in records],
            usage=[r["usage"] for r in records],
            headers=records[-1].get("headers", {}),
            budget=journal.report(),
            settings_sha256=digest(read(root / "config.json")),
        ),
    )
    print(
        canonical(
            dict(event="native_preflight_passed", samples=8, budget=journal.report())
        ),
        flush=True,
    )
    return api


def fit_training(root, data, graph, stage):
    root = Path(root)
    folder = root / "fits"
    marker = folder / (stage + "_training_seal.json")
    if marker.exists():
        return read(folder / (stage + "_BT.json"))
    rows = aggregate(root, stage, "train")
    fit = fit_stage(data, graph, stage, rows)
    fit["catalog_sha256"] = read(root / "config.json")["catalog_sha256"]
    fit["scope"] = "approved_empirical_stage_" + stage
    freeze(folder / (stage + "_counts.json"), rows)
    freeze(folder / (stage + "_BT.json"), fit)
    freeze(
        folder / (stage + "_BT_no_position.json"),
        fit_stage(data, graph, stage, rows, position=False),
    )
    ids = fit["training_node_ids"]
    uncertainty = bootstrap_bt(
        ids, rows, repetitions=100, seed=20261201, fixed=fit["fixed_utilities"]
    )
    freeze(folder / (stage + "_bootstrap.json"), uncertainty)
    import torch

    torch.set_num_threads(1)
    freeze(
        folder / (stage + "_SOURCE_THURSTONIAN.json"),
        thurstonian_sensitivity(ids, rows),
    )
    held = [e for e in graph[stage] if e["role"] == "heldout"]
    freeze(
        folder / (stage + "_reserved_predictions.json"),
        [
            dict(
                edge_stage_id=e["edge_stage_id"],
                i=e["i"],
                j=e["j"],
                original=probability(fit, e["i"], e["j"], 1),
                reversed=probability(fit, e["i"], e["j"], -1),
            )
            for e in held
        ],
    )
    files = [
        p for p in folder.glob(stage + "_*") if p.is_file() and p.name != marker.name
    ]
    files += [
        root / "phases" / (stage + "_train_complete.json"),
        root / "STIMULUS_FREEZE.json",
    ]
    freeze(
        marker,
        dict(
            stage=stage,
            created_at=datetime.now(timezone.utc).isoformat(),
            files={str(p.relative_to(root)): sha(p) for p in files},
            observed_only=True,
            reserved_labels_in_fit=0,
        ),
    )
    print(
        canonical(
            dict(
                event="training_fit_sealed",
                stage=stage,
                valid_responses=fit["valid_responses"],
                position=fit["position"],
                gradient_max=fit["gradient_max"],
            )
        ),
        flush=True,
    )
    return fit


def run_ab(root):
    root = Path(root)
    config = read(root / "config.json")
    data = load(config["catalog_path"])
    graph = read(root / "GRAPH_DESIGN.json")
    api = preflight(root, data, graph)
    for stage, role in [("A", "train"), ("A", "heldout"), ("B", "train")]:
        expected = sum(e["role"] == role for e in graph[stage]) * 20
        result = collect(
            root,
            plan_jobs(root, data, graph, stage, role),
            api,
            stage,
            role,
            concurrency=config["concurrency"],
            expected=expected,
        )
        print(canonical(dict(event="phase_completed", **result)), flush=True)
        if role == "train":
            fit_training(root, data, graph, stage)
        if stage == "A" and role == "heldout":
            from ..evaluation import paired_logloss

            fit = read(root / "fits/A_BT.json")
            rows = aggregate(root, "A", "heldout")
            pred = [probability(fit, r["i"], r["j"], r["z"]) for r in rows]
            baseline = [
                1 / (1 + __import__("math").exp(-fit["position"] * r["z"]))
                for r in rows
            ]
            freeze(
                root / "fits/A_VALIDATION.json", paired_logloss(rows, pred, baseline)
            )
    freeze(
        root / "AB_COMPLETE.json",
        dict(
            status="A_and_B_measured_and_sealed_no_composition_requests",
            budget=FastJournal(root / "jobs.sqlite", cap=30).report(),
            predictions_frozen=False,
        ),
    )
    print(
        "A/B complete. D remains gated until every selected singleton-derived prediction is frozen.",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "ab"])
    p.add_argument("--output", required=True)
    p.add_argument("--candidate")
    p.add_argument("--representations")
    p.add_argument("--recovery")
    p.add_argument("--repository", default=".")
    args = p.parse_args()
    if args.command == "prepare":
        prepare(
            args.output,
            args.repository,
            args.candidate,
            args.representations,
            args.recovery,
        )
    else:
        run_ab(args.output)


if __name__ == "__main__":
    main()
