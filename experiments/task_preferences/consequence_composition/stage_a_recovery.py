"""Independent outcome graph recovery and exact source-estimator smoke test."""

from pathlib import Path
import numpy as np
from scipy.special import expit
from .common import freeze
from .evaluation import fit_stage
from .measurement import thurstonian_sensitivity, probability
from .recovery import simulation_rows, aligned_rmse


def run(data, graph, root, repetitions=100, seed=20261202):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    nodes = [data["reference"]["id"]] + [r["id"] for r in data["outcomes"]]
    index = {s: i for i, s in enumerate(nodes)}
    train = [e for e in graph["A"] if e["role"] == "train"]
    held = [e for e in graph["A"] if e["role"] == "heldout"]
    records = []
    for magnitude in (0.25, 1.0, 2.5):
        for rep in range(repetitions):
            u = np.r_[0.0, rng.normal(0, magnitude, 72)]
            beta = 0.3
            counts = np.array(
                [
                    [
                        rng.binomial(
                            10, expit(u[index[e["i"]]] - u[index[e["j"]]] + beta * z)
                        )
                        for z in (1, -1)
                    ]
                    for e in train
                ]
            )
            rows = simulation_rows(train, counts, 10)
            fit = fit_stage(data, graph, "A", rows)
            pred = np.array([fit["utilities"][s] for s in nodes])
            hc = np.array(
                [
                    [
                        rng.binomial(
                            10, expit(u[index[e["i"]]] - u[index[e["j"]]] + beta * z)
                        )
                        for z in (1, -1)
                    ]
                    for e in held
                ]
            )
            eta = np.array(
                [
                    [
                        fit["utilities"][e["i"]]
                        - fit["utilities"][e["j"]]
                        + fit["position"] * z
                        for z in (1, -1)
                    ]
                    for e in held
                ]
            )
            ll = float(np.sum(10 * np.logaddexp(0, eta) - hc * eta) / (hc.size * 10))
            records.append(
                dict(
                    magnitude=magnitude,
                    repetition=rep,
                    utility_rmse=aligned_rmse(pred, u),
                    beta=fit["position"],
                    heldout_logloss=ll,
                )
            )
            np.savez_compressed(
                root / f"m{magnitude}_r{rep:03d}.npz",
                truth=u,
                train_counts=counts,
                heldout_counts=hc,
                fit=pred,
                beta=np.array(fit["position"]),
                heldout_logits=eta,
            )
            if magnitude == 1.0 and rep == 0:
                no_position = fit_stage(data, graph, "A", rows, position=False)
                source = thurstonian_sensitivity(nodes, rows)
                freeze(root / "SOURCE_THURSTONIAN_SYNTHETIC.json", source)
                freeze(root / "BT_SYNTHETIC.json", fit)
                freeze(root / "BT_NO_POSITION_SYNTHETIC.json", no_position)
            if rep % 25 == 0:
                print("StageA", magnitude, rep, flush=True)
    freeze(
        root / "SUMMARY.json",
        dict(
            seed=seed,
            repetitions_per_magnitude=repetitions,
            records=records,
            api_calls=0,
            scope="Initial synthetic complete outcome-graph recovery; held-out counts never passed to estimator. Source Thurstonian runs once as an adapter/numerical sensitivity, not a100-replicate robustness claim.",
            known_true_reference=0.0,
            source_scale="Source Gaussian utilities normalize mean/variance; compare predictions/ranks, never subtract their scores from BT logits.",
        ),
    )
