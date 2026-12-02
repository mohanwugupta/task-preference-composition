"""Repository ridge reuse with strictly training-only nested grouping."""

import numpy as np
from scipy.spatial.distance import cdist
from .common import digest

SEMANTIC_PROMPTS = {
    "C8x2": "Use the exact source template in prompts/C8_source.txt independently twice; each call returns up to8 features, never forced padding or paired paraphrases. Source characteristic-knowledge support annotations remain separate from strict variable24 support spans.",
    "variable24": "Decompose the exact task below into its supported atomic propositions. Use as many as needed, at most24; do not pad to a fixed count. Preserve actor bindings, polarity, scope, modality and negation. Do not infer new consequences, desirability, utility, motives or preferences. Return a JSON list with proposition, exact verbatim support span, actor, polarity (affirmed/negated/conditional). Report duplicates rather than silently dropping them. Task: {text}",
}


def validate_semantic_rows(rows, text, variable=True):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 24:
        raise ValueError(
            "Invalid variable semantic count; flag rather than truncate/pad"
        )
    for r in rows:
        if (
            set(r) != {"proposition", "support", "actor", "polarity"}
            or not all(isinstance(v, str) and v.strip() for v in r.values())
            or r["support"] not in text
            or r["polarity"] not in ("affirmed", "negated", "conditional")
        ):
            raise ValueError("Unsupported semantic proposition/schema")
    if not variable:
        raise ValueError(
            "Use source parse_features per independent C8 run; this validator is for variable24 only"
        )
    propositions = [r["proposition"].casefold().strip() for r in rows]
    return dict(
        count=len(rows),
        duplicates=len(rows) - len(set(propositions)),
        source_text_sha256=digest(text),
        rows=rows,
        semantic_validity="Human review still required; support/schema checks are not entailment proof",
    )


def validate_c8_runs(runs, stimulus_id):
    from feature_space_pilot.utility_validation.method_appendix.core import (
        parse_features,
    )

    if len(runs) != 2:
        raise ValueError("C8x2 requires two independent generation receipts")
    values = [parse_features(r, stimulus_id, 8) for r in runs]
    texts = [text for run in values for text in run]
    return dict(
        counts_by_run=[len(r) for r in values],
        count=len(texts),
        duplicates=len(texts) - len(set(x.casefold().strip() for x in texts)),
        features=texts,
        scope="Original source cap8 per independent run, no padding. Zero-row cases require explicit reviewed fallback; never silently drop a task.",
    )


def _folds(groups, train):
    unique = sorted(set(groups[i] for i in train))
    assignment = {g: i % min(5, len(unique)) for i, g in enumerate(unique)}
    if len(unique) < 2:
        raise ValueError("Need2 independent training groups")
    return [
        (
            np.array([k for k, i in enumerate(train) if assignment[groups[i]] != f]),
            np.array([k for k, i in enumerate(train) if assignment[groups[i]] == f]),
        )
        for f in sorted(set(assignment.values()))
    ]


def fit_matrix(
    x, y, train, test, groups, alphas=(0.1, 1.0, 10.0, 100.0), matrix_factory=None
):
    from feature_space_pilot.utility_validation.analysis import fit_ridge, predict_ridge

    train = list(train)
    test = list(test)
    y = np.asarray(y, float)
    if len(y) != len(train) or set(train) & set(test) or not np.isfinite(y).all():
        raise ValueError("Only aligned training targets accepted")
    x = np.asarray(x, float)
    scores = []
    for alpha in alphas:
        errors = []
        for a, b in _folds(groups, train):
            aidx = [train[k] for k in a]
            bidx = [train[k] for k in b]
            fold_x = matrix_factory(aidx) if matrix_factory else x
            model = fit_ridge(fold_x[aidx], y[a], alpha=alpha, minimum_count=0)
            pred = predict_ridge(model, fold_x[bidx])
            errors.extend(np.abs(pred - y[b]))
        scores.append(dict(alpha=float(alpha), mae=float(np.mean(errors))))
    chosen = min(scores, key=lambda r: (r["mae"], -r["alpha"]))
    final_x = matrix_factory(train) if matrix_factory else x
    model = fit_ridge(final_x[train], y, alpha=chosen["alpha"], minimum_count=0)
    return predict_ridge(model, final_x[test]), dict(
        estimator="repository fit_ridge/predict_ridge",
        training_indices=train,
        test_indices=test,
        training_targets_sha256=digest(y),
        training_group_folds=_folds(groups, train),
        tuning=scores,
        ridge=model,
        preprocessing="Training means/scales/active columns per inner fold; vocabulary and TF-IDF from inner-training rows via matrix_factory when lexical; no held-out targets accepted",
    )


def fit_kernel(x, y, train, test, groups, bandwidths=(0.15, 0.4, 1.0)):
    y = np.asarray(y, float)
    train = list(train)
    test = list(test)
    if len(y) != len(train) or set(train) & set(test):
        raise ValueError("Only aligned training targets accepted")
    scores = []
    for h in bandwidths:
        errors = []
        for a, b in _folds(groups, train):
            w = np.exp(
                -cdist(x[np.asarray(train)[b]], x[np.asarray(train)[a]], "sqeuclidean")
                / (2 * h * h)
            )
            w /= np.maximum(w.sum(1, keepdims=True), 1e-300)
            errors.extend(np.abs(w @ y[a] - y[b]))
        scores.append(dict(bandwidth=h, mae=float(np.mean(errors))))
    h = min(scores, key=lambda r: r["mae"])["bandwidth"]
    w = np.exp(-cdist(x[test], x[train], "sqeuclidean") / (2 * h * h))
    w /= np.maximum(w.sum(1, keepdims=True), 1e-300)
    return w @ y, dict(
        estimator="Similarity Gaussian kernel average",
        bandwidth=h,
        tuning=scores,
        training_indices=train,
        test_indices=test,
        training_targets_sha256=digest(y),
    )


def primary_bank(data, cache, y_by_id):
    from pathlib import Path
    from .representations import lexical_design

    tasks = data["tasks"]
    ids = [t["id"] for t in tasks]
    train = [i for i, t in enumerate(tasks) if t["n_features"] <= 1]
    test = [i for i, t in enumerate(tasks) if t["n_features"] >= 2]
    if set(y_by_id) != {ids[i] for i in train}:
        raise ValueError(
            "Exactly438 StageB targets required; composition targets prohibited"
        )
    y = np.array([y_by_id[ids[i]] for i in train])
    texts = [t["text"] for t in tasks]
    groups = [digest(t["active"] or ["baseline", t["base"]]) for t in tasks]
    cache = Path(cache)
    results = {}
    params = {}
    length = np.array([[t["characters"], t["words"]] for t in tasks])
    count = np.array([[t["n_features"]] for t in tasks])
    features = [(f["id"], r) for f in data["primitives"]["features"] for r in (1, 2, 3)]
    fidx = {fr: i for i, fr in enumerate(features)}
    baseidx = {b["id"]: i for i, b in enumerate(data["primitives"]["base_tasks"])}
    indicators = np.zeros((len(tasks), 78))
    for i, t in enumerate(tasks):
        indicators[i, baseidx[t["base"]]] = 1
        for fr in t["active"]:
            indicators[i, 6 + fidx[tuple(fr)]] = 1
    matrices = dict(
        length_only=length,
        consequence_count_only=count,
        controlled_indicators=indicators,
    )
    for name in ("contextual_sum", "contextual_mean", "whole_task"):
        path = cache / (name + ".npy")
        if path.exists():
            matrices[name] = np.load(path, allow_pickle=False)
    for name, x in matrices.items():
        results[name], params[name] = fit_matrix(x, y, train, test, groups)
    for name in ("counts", "presence", "relative_frequency", "tfidf"):
        lexical_metadata = {}

        def factory(train_indices):
            counts, freq, metadata = lexical_design(texts, train_indices)
            lexical_metadata.clear()
            lexical_metadata.update(metadata)
            if name == "counts":
                return counts.toarray()
            if name == "presence":
                return (counts > 0).toarray().astype(float)
            if name == "relative_frequency":
                return freq.toarray()
            from sklearn.feature_extraction.text import TfidfTransformer

            t = TfidfTransformer(norm=None)
            t.fit(counts[train_indices])
            lexical_metadata["idf"] = t.idf_.tolist()
            return t.transform(counts).toarray()

        results["lexical_" + name], params["lexical_" + name] = fit_matrix(
            np.zeros((len(tasks), 1)), y, train, test, groups, matrix_factory=factory
        )
        params["lexical_" + name]["lexical_preprocessing"] = dict(lexical_metadata)
    if "whole_task" in matrices:
        results["whole_task_kernel"], params["whole_task_kernel"] = fit_kernel(
            matrices["whole_task"], y, train, test, groups
        )
        nearest = np.argmin(
            cdist(
                matrices["whole_task"][test],
                matrices["whole_task"][train],
                "sqeuclidean",
            ),
            axis=1,
        )
        results["whole_task_nearest_neighbor"] = y[nearest]
        params["whole_task_nearest_neighbor"] = dict(
            training_indices=train,
            test_indices=test,
            matched_training_indices=[train[int(k)] for k in nearest],
            distance="Squared Euclidean on pinned whole-task unit vectors; target-blind matches",
        )
    return dict(
        test_ids=[ids[i] for i in test],
        predictions={name: values.tolist() for name, values in results.items()},
        parameters=params,
        scope="StageB-only primary computational bank; no empirical labels available yet; unavailable arms in MODEL_REGISTRY.json",
    )
