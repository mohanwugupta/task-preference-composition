"""Retain full fitted parameters and every local contrast for initial precision audit."""

from pathlib import Path
import itertools
import numpy as np
from .design import inventory, graphs
from .recovery import simulation_rows
from .measurement import fit_bt
from .common import freeze, csv_write, digest


def run(source, root):
    source = Path(source)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    data = inventory()
    graph = graphs(data)
    tasks = data["tasks"]
    ids = [t["id"] for t in tasks]
    ix = {s: i for i, s in enumerate(ids)}
    Bids = [t["id"] for t in tasks if t["n_features"] <= 1]
    D = graph["D"]
    mask = np.array([e["role"] == "train" for e in D])
    edges = [e for e in D if e["role"] == "train"]
    lookup = {(t["base"], tuple(map(tuple, t["active"]))): t["id"] for t in tasks}
    contrasts = []
    errors = []
    for rep in range(100):
        key = f"moderate_n10_full_{rep:03d}"
        array = np.load(source / "draws" / (key + ".npz"), allow_pickle=False)
        bf = fit_bt(Bids, simulation_rows(graph["B"], array["B_counts"], 10))
        estimate = np.array([bf["utilities"][s] for s in Bids])
        np.testing.assert_allclose(estimate, array["B_fit"], rtol=1e-6, atol=1e-6)
        assert abs(bf["position"] - float(array["position"])) < 1e-8
        df = fit_bt(
            ids,
            simulation_rows(edges, array["D_counts"][0][mask], 10),
            fixed=bf["utilities"],
            position_fixed=bf["position"],
        )
        freeze(root / (key + "_B_fit.json"), bf)
        freeze(root / (key + "_D_fit.json"), df)
        du = np.array([df["utilities"][s] for s in ids])
        truth = array["truths"][0]
        for t in tasks:
            if t["n_features"] != 3:
                continue
            active = list(map(tuple, t["active"]))
            value = 0.0
            true = 0.0
            for bits in itertools.product((0, 1), repeat=3):
                subset = tuple(a for a, b in zip(active, bits) if b)
                node = lookup[t["base"], subset]
                sign = (-1) ** (3 - sum(bits))
                value += sign * du[ix[node]]
                true += sign * float(truth[ix[node]])
            contrasts.append(
                dict(
                    case=key,
                    task_id=t["id"],
                    base=t["base"],
                    triplet=t["triplets"][0],
                    pure_three_way=value,
                    true_pure_three_way=true,
                    error=value - true,
                )
            )
        if rep == 0:
            npfit = fit_bt(
                ids,
                simulation_rows(edges, array["D_counts"][0][mask], 10),
                fixed=bf["utilities"],
                position=False,
                position_fixed=0.0,
            )
            freeze(root / "D_NO_POSITION_SENSITIVITY.json", npfit)
            joint = fit_bt(
                ids,
                simulation_rows(edges, array["D_counts"][0][mask], 10),
                fixed={next(t["id"] for t in tasks if t["n_features"] == 0): 0.0},
            )
            freeze(root / "D_JOINT_DESCRIPTIVE_SENSITIVITY.json", joint)
        if rep % 25 == 0:
            print("Retained local fits", rep, flush=True)
    csv_write(root / "local_three_way_contrasts.csv", contrasts)
    freeze(
        root / "SUMMARY.json",
        dict(
            repetitions=100,
            contrasts=len(contrasts),
            full_fits_retained=200,
            extra_sensitivity_fits=2,
            source_recovery=str(source),
            api_calls=0,
            scope="Deterministic replay of moderate/additive/default precision fits, preserving full parameters and all194400 dependent local contrasts. No new simulation scenarios, thresholds or preferences.",
            source_code_sha256=digest(Path(__file__).read_text()),
        ),
    )
