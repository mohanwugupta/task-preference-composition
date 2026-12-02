"""Singleton-derived rules and an explicit pre-acquisition freeze boundary."""

from datetime import datetime, timezone
from pathlib import Path
from scipy.special import expit
from .common import freeze, read, sha, digest


def controlled_predictions(data, singleton_utilities):
    expected = {t["id"] for t in data["tasks"] if t["n_features"] <= 1}
    if set(singleton_utilities) != expected:
        raise ValueError(
            "Only all438 baseline/singleton utilities accepted; no composition labels"
        )
    lookup = {
        (t["base"], tuple(map(tuple, t["active"]))): t["id"] for t in data["tasks"]
    }
    result = {}
    for t in data["tasks"]:
        base = singleton_utilities[lookup[t["base"], ()]]
        delta = [
            singleton_utilities[lookup[t["base"], ((f, r),)]] - base
            for f, r in t["active"]
        ]
        count = len(delta)
        total = sum(delta)
        result[t["id"]] = dict(
            additive=base + total,
            normalized_half=base + total / (count**0.5) if count else base,
            incremental_mean=base + total / count if count else base,
            training_mean=sum(singleton_utilities.values()) / len(singleton_utilities),
        )
    return result


def contrasts(values, features):
    from itertools import combinations

    def u(fs):
        return values[tuple(sorted(fs))]

    pair = sum(
        u(p) - sum(u((f,)) for f in p) + u(()) for p in combinations(features, 2)
    )
    residual = (
        u(features) - sum(u((f,)) for f in features) + (len(features) - 1) * u(())
    )
    return dict(
        additive_residual=residual,
        pair_interactions_sum=pair,
        pure_three_way=residual - pair if len(features) == 3 else None,
    )


def freeze_predictions(
    root, data, graph, fit, dependencies, empirical=False, additional_models=None
):
    root = Path(root)
    if empirical:
        if fit.get("scope") != "approved_empirical_stage_B" or fit.get("stage") != "B":
            raise PermissionError(
                "Empirical freeze needs approved, sealed Stage-B receipts/fit; synthetic inputs cannot authorize acquisition"
            )
        for name in (
            "stage_A_seal",
            "stage_B_seal",
            "approved_protocol",
            "representations",
            "splits",
        ):
            if name not in dependencies:
                raise PermissionError("Missing required freeze dependency: " + name)
        for name, entry in dependencies.items():
            if (
                not isinstance(entry, dict)
                or "path" not in entry
                or "sha256" not in entry
                or sha(entry["path"]) != entry["sha256"]
            ):
                raise PermissionError(
                    "Freeze dependency does not match an immutable file: " + name
                )
        if (root / "composition_acquisition_started.json").exists():
            raise PermissionError(
                "Composition observations already exist; cannot make a prospective primary freeze"
            )
    predictions = controlled_predictions(data, fit["utilities"])
    for name, model in (additional_models or {}).items():
        if set(model["predictions"]) != set(predictions) or not set(
            model["training_ids"]
        ) <= set(fit["utilities"]):
            raise ValueError(
                "Additional models require every task prediction and StageB-only training IDs"
            )
        for node in predictions:
            predictions[node][name] = float(model["predictions"][node])
    models = list(next(iter(predictions.values())))
    edge_predictions = {
        e["edge_stage_id"]: {
            m: dict(
                original=float(
                    expit(
                        predictions[e["i"]][m]
                        - predictions[e["j"]][m]
                        + fit["position"]
                    )
                ),
                reversed=float(
                    expit(
                        predictions[e["i"]][m]
                        - predictions[e["j"]][m]
                        - fit["position"]
                    )
                ),
            )
            for m in models
        }
        for e in graph["D"]
    }
    root.mkdir(parents=True, exist_ok=True)
    freeze(
        root / "task_predictions.json",
        dict(scope="empirical" if empirical else "synthetic", predictions=predictions),
    )
    freeze(
        root / "edge_predictions.json",
        dict(
            scope="empirical" if empirical else "synthetic",
            predictions=edge_predictions,
        ),
    )
    return freeze(
        root / "PREDICTIONS_SEAL.json",
        dict(
            scope=(
                "approved_empirical"
                if empirical
                else "synthetic_not_acquisition_approval"
            ),
            created_at=datetime.now(timezone.utc).isoformat(),
            task_count=len(predictions),
            edge_count=len(edge_predictions),
            task_predictions_sha256=sha(root / "task_predictions.json"),
            edge_predictions_sha256=sha(root / "edge_predictions.json"),
            stage_B_fit_sha256=digest(fit),
            additional_models_sha256=digest(additional_models or {}),
            dependencies=dependencies,
            models=models,
            missing_models="See model registry; unavailable arms must not be silently omitted.",
        ),
    )


def require_composition_freeze(root):
    root = Path(root)
    path = root / "PREDICTIONS_SEAL.json"
    if not path.exists():
        raise PermissionError(
            "Singleton-derived predictions must be sealed before any composition preference acquisition"
        )
    seal = read(path)
    if seal.get("scope") != "approved_empirical" or seal["task_count"] != 4164:
        raise PermissionError(
            "Synthetic/incomplete freezes cannot authorize empirical composition acquisition"
        )
    for key, file in [
        ("task_predictions_sha256", "task_predictions.json"),
        ("edge_predictions_sha256", "edge_predictions.json"),
    ]:
        if sha(root / file) != seal[key]:
            raise PermissionError("Frozen predictions changed")
    return seal
