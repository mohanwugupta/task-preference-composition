"""Draft native-Chat pricing; exact serialized proxy counts are not provider counts."""

from collections import defaultdict
from .common import freeze, csv_write, canonical, digest, read
from .design import HERE
from .execution import payload

PRICE_SOURCE = "https://developers.openai.com/api/docs/models/gpt-6-luna"


def price(proxy_tokens, bound_tokens, output_tokens=10, requests=1):
    return dict(
        requests=requests,
        proxy_input_tokens=proxy_tokens,
        conservative_byte_input_bound=bound_tokens,
        expected_uncached_usd=proxy_tokens * 0.1 / 1e6 + requests * 4 * 0.5 / 1e6,
        conservative_reserved_usd=bound_tokens * 0.35 / 1e6
        + requests * output_tokens * 0.5 / 1e6,
    )


def estimate(data, graph, root):
    from feature_space_pilot.token_accounting import _encoding, TABLE_SHA256

    # The historical tokenizer rejects Luna. Explicit proxy only, never a served-model substitution.
    encoding = _encoding("gpt-4o")
    nodes = {
        r["id"]: r["text"]
        for r in data["tasks"] + data["outcomes"] + [data["reference"]]
    }
    totals = defaultdict(lambda: [0, 0, 0])
    rows = []
    for edges in graph.values():
        for e in edges:
            for z in (1, -1):
                p = payload(e, nodes, z)
                serial = canonical(p)
                tokens = len(encoding.encode(serial, disallowed_special=()))
                bound = len(serial.encode()) + 256
                key = e["stage"] + "_" + e["role"]
                totals[key][0] += tokens * 10
                totals[key][1] += bound * 10
                totals[key][2] += 10
                rows.append(
                    dict(
                        edge_stage_id=e["edge_stage_id"],
                        orientation=z,
                        payload_sha256=digest(p),
                        serialized_proxy_tokens=tokens,
                        utf8_bytes=len(serial.encode()),
                        framing_reserve=256,
                        default_repetitions=10,
                    )
                )
    csv_write(root / "payload_costs.csv", rows)
    stages = {s: price(t, b, requests=n) for s, (t, b, n) in totals.items()}
    grand = [sum(x[i] for x in totals.values()) for i in range(3)]
    primary = price(grand[0], grand[1], requests=grand[2])
    scenarios = {
        str(n): price(
            grand[0] * n // 10, grand[1] * n // 10, requests=grand[2] * n // 10
        )
        for n in (5, 10, 20)
    }
    return freeze(
        root / "COST_PLAN.json",
        dict(
            status="budget_ceiling_authorized_protocol_review_pending",
            approved_dollars=read(HERE / "BUDGET_AUTHORIZATION.json")[
                "budget_ceiling_usd"
            ],
            allocation_approved=False,
            model="gpt-6-luna",
            endpoint="/v1/chat/completions",
            price_source=PRICE_SOURCE,
            price_checked_date="2026-12-01",
            rates_per_million=dict(
                input=0.1, cached_input=0.01, cache_write=0.125, output=0.5
            ),
            reservation_assumptions="No cache discounts. Reserve input plus0.25/M possible extended cache writing, deliberately additive and conservative;10 output tokens, UTF8 payload bytes+256 framing per request. Not a guaranteed provider ceiling until native preflight validates tokenizer/framing/output cap. No paid retries of sent/unknown requests; all unknown liabilities remain reserved. Expected proxy scenario assumes4 output tokens.",
            tokenizer=dict(
                encoding=encoding.name,
                table_sha256=TABLE_SHA256,
                model_mapping="gpt-4o ONLY to select historical pinned o200k proxy; no model call or model substitution",
                exact_provider_counts=False,
                blocker="Archived tokenizer has no verified gpt-6-luna mapping. Exact provider-native counts/preflight remain required; do not claim proxy counts are exact Luna tokens.",
            ),
            stages=stages,
            primary=primary,
            repetition_alternatives=scenarios,
            subsequent_ratings=dict(
                requests=21180,
                status="separate later approval; exact rating protocol/payload not yet frozen",
                illustrative_reserve_usd=price(0, 21180 * 2048, requests=21180)[
                    "conservative_reserved_usd"
                ],
            ),
            excluded_stages=dict(
                semantic_C8x2_requests=8328,
                semantic_variable24_requests=4164,
                semantic_generation="Separate unapproved model/protocol; proposed max1000 output tokens per response => output-only6.246USD at Luna rate, plus input/cache costs; not a complete budget",
                semantic_review="Human review no API cost; optional judging requires separate explicit quote",
                smoke_tests="Unapproved; define exact native10-token cap and receipts before activation",
                appendix_B="Independent old960-task arm, no collection in this budget",
                execution="Unspecified later study; not priced or authorized",
            ),
            offline_api_calls=0,
        ),
    )
