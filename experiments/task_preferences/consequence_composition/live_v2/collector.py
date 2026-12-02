"""Bounded replenishing queue, durable per-job receipts, phase-level audit seals."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import defaultdict, deque
import json, threading, time, sqlite3, signal
from .journal import FastJournal
from .transport import dispatch, quote, gate
from ..common import read, freeze, canonical, digest, sha

STOP = threading.Event()


class Pacer:
    def __init__(self):
        self.requests = 60000
        self.tokens = 150000000
        self.events = deque()
        self.event_by_job = {}

    def update(self, headers):
        for name, attribute in [
            ("x-ratelimit-limit-requests", "requests"),
            ("x-ratelimit-limit-tokens", "tokens"),
        ]:
            if name in headers:
                try:
                    setattr(self, attribute, max(1, int(headers[name])))
                except ValueError:
                    raise ValueError("Unrecognized native rate-limit header")

    def wait(self, job):
        tokens = (
            len(canonical(job["payload"]).encode())
            + 256
            + job["payload"].get("max_completion_tokens", job["payload"].get("max_output_tokens", 0))
        )
        while True:
            now = time.monotonic()
            while self.events and self.events[0][0] < now - 60:
                expired = self.events.popleft()
                self.event_by_job.pop(expired[2], None)
            if len(self.events) + 1 <= max(1, int(self.requests * 0.65)) and sum(
                x[1] for x in self.events
            ) + tokens <= max(tokens, int(self.tokens * 0.65)):
                event = [now, tokens, job.get("job_id")]
                self.events.append(event)
                self.event_by_job[job.get("job_id")] = event
                return
            if STOP.is_set():
                raise RuntimeError("Collection interrupted before dispatch")
            time.sleep(0.1)


    def reconcile(self, record):
        job=record.get('job', {});event=self.event_by_job.get(job.get('job_id'))
        if event is None:return
        usage=record.get('usage', {});inp=usage.get('prompt_tokens',usage.get('input_tokens'))
        if inp is None:return
        if type(inp)!=int or inp<0:raise ValueError('Invalid reported rate-limit input count')
        payload=job['payload'];cap=payload.get('max_completion_tokens',payload.get('max_output_tokens',0))
        actual_output=usage.get('completion_tokens',usage.get('output_tokens',0))
        event[1]=inp+max(cap,actual_output)


def reviewed_missing_choice(root,job):
    root=Path(root);policy=root/'CHOICE_TRANSPORT_MISSING_POLICY.json';jid=job['job_id'];path=root/'receipts'/jid/'response.json'
    if not policy.exists() or not path.exists():raise PermissionError('No reviewed transport missingness policy')
    p=read(policy);rec=read(path)
    if p.get('action')!='retain_transport_missing_no_requery' or job['stage'] not in p['allowed_stages'] or rec['job']!=job or rec.get('status')!='unknown' or rec.get('cost_usd') is not None or rec.get('error_class') not in ('APIConnectionError','APITimeoutError') or rec.get('http_status') is not None or rec.get('returned_model_id') is not None:
        raise PermissionError('Transport disposition cannot excuse this response')
    decision=root/'choice_missing_dispositions'/(jid+'.json')
    if not decision.exists():
        if len(list(decision.parent.glob('*.json')))>=p['maximum_missing_calls']:raise PermissionError('Transport missingness exceeds declared bound')
        freeze(decision,dict(job_id=jid,stage=job['stage'],role=job['role'],receipt_sha256=sha(path),policy_sha256=sha(policy),owner=p['owner'],no_requery=True,unknown_liability_retained=True,choice_observation=None))
    if read(decision)['receipt_sha256']!=sha(path):raise PermissionError('Missing choice receipt changed')
    return rec


def collect(root, jobs, api, stage, role, concurrency=32, expected=None, pace=True, phase_name=None):
    root = Path(root)
    name = phase_name or stage + "_" + role
    marker = root / "phases" / (name + "_complete.json")
    if marker.exists():
        result = read(marker)
        if result["valid_rate"] < 0.99:
            raise RuntimeError("Previous phase failed validity gate; no resampling")
        if expected is not None and result["planned"] != expected:
            raise ValueError("Completed phase schedule size differs")
        if sha(root / result["receipt_manifest"]) != result["receipt_manifest_sha256"]:
            raise ValueError("Completed phase manifest changed")
        return result
    gate(root, stage, role)
    journal = FastJournal(root / "jobs.sqlite", cap=30)
    pacer = Pacer()
    if pace:
        pacer.update(getattr(api, "last_headers", {}))
    ids = []
    valid = 0
    total = 0
    reused = 0
    errors = []
    started = time.monotonic()
    iterator = iter(jobs)
    exhausted = False
    completed_since_log = 0
    # SIGINT drains in-flight requests. No automatic query retries or request substitutions.
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, lambda *_: STOP.set())
        signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {}
        while pending or not exhausted:
            while (
                not exhausted
                and not STOP.is_set()
                and not errors
                and len(pending) < concurrency
            ):
                try:
                    job = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                if job["stage"] != stage or job["role"] != role:
                    raise ValueError("Mixed collection phase")
                ids.append(job["job_id"])
                state = journal.state(job["job_id"])
                if state == "complete":
                    rec = journal.result(job["job_id"])
                    total += 1
                    valid += rec["status"] == "valid"
                    reused += 1
                    continue
                if state == 'unknown':
                    try:
                        reviewed_missing_choice(root,job);total+=1;reused+=1
                        continue
                    except PermissionError:pass
                if state in ("sent", "unknown", "overrun"):
                    errors.append("Prior uncertain request: " + job["job_id"])
                    break
                if pace:
                    pacer.wait(job)
                pending[pool.submit(dispatch, root, job, journal, api)] = job["job_id"]
            if pending:
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    jid=pending.pop(future)
                    try:
                        rec = future.result()
                        total += 1
                        valid += rec["status"] == "valid"
                        completed_since_log += 1
                        if pace:
                            pacer.update(rec.get("headers", {}))
                            pacer.reconcile(rec)
                    except Exception as exc:
                        try:
                            rec=journal.result(jid);reviewed_missing_choice(root,rec['job']);total+=1;completed_since_log+=1
                            print(canonical(dict(event='choice_transport_missing_retained',job_id=jid,no_requery=True)),flush=True)
                        except PermissionError:errors.append(type(exc).__name__ + ": " + str(exc))
                if completed_since_log >= 100:
                    print(
                        canonical(
                            dict(
                                event="collection",
                                phase=name,
                                completed=total,
                                expected=expected,
                                valid=valid,
                                in_flight=len(pending),
                                seconds=round(time.monotonic() - started, 1),
                                budget=journal.report(),
                            )
                        ),
                        flush=True,
                    )
                    completed_since_log = 0
            elif errors or STOP.is_set():
                break
            if errors or STOP.is_set():
                exhausted = True
    if errors or STOP.is_set():
        freeze(
            root / "interruptions" / ("stop_" + str(time.time_ns()) + ".json"),
            dict(
                phase=name,
                errors=errors,
                stop_requested=STOP.is_set(),
                budget=journal.report(),
                no_retries=True,
            ),
        )
        raise RuntimeError("Phase stopped with liabilities preserved: " + str(errors))
    if expected is not None and total != expected:
        raise ValueError("Collection did not cover every planned request")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate job in planned phase")
    # Individual immutable files are canonical; the manifest seals their exact bytes.
    manifest = root / "phases" / (name + "_receipt_manifest.jsonl")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x") as f:
        for jid in ids:
            p = root / "receipts" / jid / "response.json"
            r = read(p)
            f.write(
                canonical(
                    dict(
                        job_id=jid,
                        path=str(p.relative_to(root)),
                        sha256=sha(p),
                        status=r["status"],
                        request_sha256=r["request_sha256"],
                        cost_usd=r["cost_usd"],
                    )
                )
                + "\n"
            )
    result = dict(
        phase=name,
        planned=total,
        valid=valid,
        invalid=total - valid,
        valid_rate=valid / total,
        reused=reused,
        receipt_manifest=str(manifest.relative_to(root)),
        receipt_manifest_sha256=sha(manifest),
        budget=journal.report(),
        seconds=time.monotonic() - started,
    )
    freeze(marker, result)
    if result["valid_rate"] < 0.99:
        raise RuntimeError(
            "Returned-response validity below proposed99% criterion; no feature screening or resampling"
        )
    return result


def aggregate(root, stage, role):
    conn = sqlite3.connect((Path(root) / "jobs.sqlite").resolve())
    config = read(Path(root) / "config.json") if (Path(root) / "config.json").exists() else {}
    run_filter = config.get("measurement_run_id_filter")
    counts = defaultdict(lambda: [0, 0, 0])
    meta = {}
    cursor = conn.execute(
        "SELECT request,response FROM jobs WHERE json_extract(request,'$.stage')=? AND json_extract(request,'$.role')=?",
        (stage, role),
    )
    for request, response in cursor:
        job = json.loads(request)
        if run_filter and job.get("run_id") != run_filter:
            continue
        r = json.loads(response) if response else {}
        key = (job["i"], job["j"], job["orientation"])
        counts[key][2] += 1
        meta[key] = job
        if r.get("status") == "valid":
            counts[key][1] += 1
            counts[key][0] += r["choice"] == job["i"]
    conn.close()
    return [
        dict(
            i=i,
            j=j,
            z=z,
            wins=c[0],
            n=c[1],
            attempts=c[2],
            role=role,
            edge_stage_id=meta[i, j, z]["edge_stage_id"],
        )
        for (i, j, z), c in sorted(counts.items())
    ]
