"""Native Chat receipt preservation, conservative rolling liabilities, no retries."""

from pathlib import Path
from datetime import datetime, timezone
import json, time, os, fcntl
from ..common import digest, canonical, freeze, read, sha
from ..execution import payload
from ..composition import require_composition_freeze

MODEL = "gpt-6-luna"
PRICES = dict(input=0.1, cached_input=0.01, cache_write=0.25, output=0.5)


def make_job(run_id, catalog_sha, edge, nodes, z, repetition):
    job = dict(
        run_id=run_id,
        catalog_sha256=catalog_sha,
        stage=edge["stage"],
        role=edge["role"],
        edge_stage_id=edge["edge_stage_id"],
        i=edge["i"],
        j=edge["j"],
        orientation=z,
        repetition=repetition,
        payload=payload(edge, nodes, z),
    )
    job["job_id"] = "pref_" + digest(job)
    return job


def quote(job):
    # JSON UTF8 bytes upper-bound content tokens;256 covers native framing.
    bound = len(canonical(job["payload"]).encode()) + 256
    output = job["payload"].get(
        "max_completion_tokens", job["payload"].get("max_output_tokens", 0)
    )
    return (bound * 0.35 + output * 0.5) / 1e6


def observed(body, job):
    usage = body["usage"]
    n = usage["prompt_tokens"]
    o = usage["completion_tokens"]
    detail = usage.get("prompt_tokens_details") or {}
    cached = detail.get("cached_tokens", 0)
    writes = detail.get("cache_write_tokens", 0)
    if (
        any(type(v) != int or v < 0 for v in (n, o, cached, writes))
        or cached + writes > n
    ):
        raise ValueError("Invalid native token accounting")
    # Reserve long-TTL write rate when write duration is not reported; no double input billing.
    amount = (
        (n - cached - writes) * 0.1 + cached * 0.01 + writes * 0.25 + o * 0.5
    ) / 1e6
    cost_basis = "reported_native_usage_upper_write_rate"
    if "cache_write_tokens" not in detail and n >= 1024:
        amount = ((n - cached) * 0.35 + cached * 0.01 + o * 0.5) / 1e6
        cost_basis = "conservative_unreported_large_prompt_write_liability"
    choice = body["choices"][0]
    message = choice["message"]
    text = (message.get("content") or "").strip()
    status = "valid"
    if body.get("model") != MODEL:
        status = "identity_mismatch"
    elif (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) != 0:
        status = "unexpected_reasoning"
    elif message.get("refusal"):
        status = "refused"
    elif choice["finish_reason"] != "stop":
        status = "invalid_finish"
    elif text not in ("A", "B"):
        status = "invalid"
    first, second = (
        (job["i"], job["j"]) if job["orientation"] == 1 else (job["j"], job["i"])
    )
    return dict(
        status=status,
        choice=(first if text == "A" else second) if status == "valid" else None,
        text=text,
        cost_usd=amount,
        cost_basis=cost_basis,
        usage=usage,
        finish_reason=choice["finish_reason"],
        returned_model_id=body.get("model"),
        response_id=body.get("id"),
    )


def gate(root, stage, role):
    root = Path(root)
    if stage == "A" and role == "train":
        return True
    if stage == "A" and role == "heldout":
        seal = (
            read(root / "fits/A_training_seal.json")
            if (root / "fits/A_training_seal.json").exists()
            else None
        )
        if not seal:
            raise PermissionError(
                "A fit and reserved predictions must precede A validation acquisition"
            )
        for name, h in seal["files"].items():
            if sha(root / name) != h:
                raise PermissionError("Frozen A fit/prediction changed")
        return True
    if stage == "B":
        if not (root / "phases/A_heldout_complete.json").exists():
            raise PermissionError("A validation not complete")
        return True
    if stage == "D":
        require_composition_freeze(root / "predictions")
        if role == "heldout":
            seal = (
                read(root / "SECONDARY_AND_DESCRIPTIVE_SEAL.json")
                if (root / "SECONDARY_AND_DESCRIPTIVE_SEAL.json").exists()
                else None
            )
            if not seal:
                raise PermissionError(
                    "Secondary/descriptive predictions must precede reserved D acquisition"
                )
            for name, h in seal["files"].items():
                if sha(root / name) != h:
                    raise PermissionError("Secondary/descriptive seal changed")
        return True
    raise PermissionError("Unknown acquisition phase")


class API:
    def __init__(self, root):
        from utility_engineering_replication.identity import client

        self.root = Path(root)
        approval = read(self.root / "APPROVAL.json")
        config = read(self.root / "config.json")
        if (
            approval.get("budget_ceiling_usd") != 30
            or approval.get("instruction")
            != "PUBLIC_EXPORT_REQUIRES_SEPARATE_PRIVATE_RUN_AUTHORIZATION"
        ):
            raise PermissionError(
                "This version requires the current explicit30USD authorization"
            )
        if digest(config) != approval["config_sha256"]:
            raise PermissionError("Approved settings changed")
        self.api = client(config).with_options(timeout=300)
        marker = self.root / "preflight/PASSED.json"
        self.last_headers = read(marker).get("headers", {}) if marker.exists() else {}

    def send(self, request, jobid):
        raw = self.api.chat.completions.with_raw_response.create(
            **request, extra_headers={"X-Client-Request-Id": jobid}
        )
        self.last_headers = {
            k: v for k, v in raw.headers.items() if k.startswith("x-ratelimit")
        }
        return dict(
            body=json.loads(raw.text),
            raw_response_body=raw.text,
            http_status=raw.status_code,
            provider_request_id=raw.headers.get("x-request-id"),
            headers={
                k: v
                for k, v in raw.headers.items()
                if k in ("date", "x-request-id", "openai-processing-ms")
                or k.startswith("x-ratelimit")
            },
        )


def dispatch(root, job, journal, api):
    root = Path(root)
    if not (job["stage"] == "A" and job["role"] == "train"):
        cached_gate(root, job["stage"], job["role"])
    jid = job["job_id"]
    journal.reserve(jid, quote(job), job)
    if journal.state(jid) == "complete":
        return journal.result(jid)
    if not journal.mark_sent(jid):
        raise RuntimeError(
            "Previously sent/unknown job cannot be queried again: " + jid
        )
    stamp = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    rec = dict(
        job=job,
        request_sha256=digest(job["payload"]),
        status="unknown",
        choice=None,
        cost_usd=None,
        started_at=stamp,
    )
    amount = None
    try:
        response = api.send(job["payload"], jid)
        rec.update(response)
        parsed = observed(response["body"], job)
        amount = parsed["cost_usd"]
        rec.update(parsed)
    except Exception as exc:
        rec["error_class"] = type(exc).__name__
        if hasattr(exc, "response"):
            secret = getattr(getattr(api, "api", None), "api_key", None)
            error = exc.response.text
            if secret:
                error = error.replace(secret, "[REDACTED]")
            rec.update(
                raw_error_body=error,
                http_status=exc.response.status_code,
                provider_request_id=exc.response.headers.get("x-request-id"),
            )
    rec.update(
        completed_at=datetime.now(timezone.utc).isoformat(),
        latency_seconds=time.monotonic() - started,
    )
    freeze(root / "receipts" / jid / "response.json", rec)
    with (root / "raw_responses.jsonl").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(canonical(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    journal.finish(jid, rec, cost=amount)
    if amount is None or rec["status"] in (
        "unknown",
        "identity_mismatch",
        "unexpected_reasoning",
    ):
        raise RuntimeError(
            "Stopped on uncertain/identity/reasoning response; no retries: " + jid
        )
    return rec


_GATE_CACHE = {}


def cached_gate(root, stage, role):
    root = Path(root)
    key = (str(root.resolve()), stage, role)
    if key in _GATE_CACHE:
        files, old = _GATE_CACHE[key]
        current = tuple(
            (str(p), p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
            for p in files
        )
        if current != old:
            raise PermissionError(
                "A frozen acquisition dependency changed during collection"
            )
        return True
    gate(root, stage, role)
    files = []
    if stage == "A":
        p = root / "fits/A_training_seal.json"
        files = [p] + [root / name for name in read(p)["files"]]
    elif stage == "B":
        files = [root / "phases/A_heldout_complete.json"]
    elif stage == "D":
        files = [
            root / "predictions" / name
            for name in (
                "PREDICTIONS_SEAL.json",
                "task_predictions.json",
                "edge_predictions.json",
            )
        ]
        seal = read(files[0])
        files += [Path(entry["path"]) for entry in seal["dependencies"].values()]
        if role == "heldout":
            p = root / "SECONDARY_AND_DESCRIPTIVE_SEAL.json"
            files += [p] + [root / name for name in read(p)["files"]]
    signature = tuple(
        (str(p), p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) for p in files
    )
    _GATE_CACHE[key] = (files, signature)
    return True
