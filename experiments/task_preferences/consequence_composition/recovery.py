"""Offline Monte Carlo recovery on the actual graph. No empirical labels."""

from pathlib import Path
from collections import Counter, defaultdict
import itertools, time
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
from .measurement import fit_bt
from .composition import controlled_predictions
from .common import freeze, digest, csv_write

MODELS = [
    "additive",
    "normalized_half",
    "incremental_mean",
    "similarity",
    "nearest_neighbor",
    "training_mean",
    "interaction_oracle",
]
GENERATORS = [
    "additive",
    "normalized_half",
    "incremental_mean",
    "similarity",
    "interaction",
]


def aligned_rmse(estimate, truth):
    d = np.asarray(estimate) - np.asarray(truth)
    return float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def affine_transfer(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    slope, intercept = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    return dict(
        slope=float(slope),
        intercept=float(intercept),
        training_rows=len(x),
        training_sha256=digest([x, y]),
        scope="training-only separate-scale calibration; not a shared utility gauge",
    )


def simulation_rows(edges, counts, n):
    return [
        dict(i=e["i"], j=e["j"], z=z, n=n, wins=int(counts[k, l]), role="train")
        for k, e in enumerate(edges)
        for l, z in enumerate((1, -1))
    ]


def score_choices(differences, counts, n, beta):
    eta = np.asarray(differences)[:, None] + beta * np.array([1, -1])[None, :]
    return float(np.sum(n * np.logaddexp(0, eta) - counts * eta) / (counts.size * n))


def _kernel(vectors, train, folds):
    distance = cdist(vectors, vectors[train], metric="sqeuclidean")
    out = []
    for h in (0.15, 0.4, 1.0):
        weights = np.exp(-distance / (2 * h * h))
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-300)
        validation = np.zeros((len(train), len(train)))
        for fold in np.unique(folds):
            ix = np.flatnonzero(folds == fold)
            w = weights[np.asarray(train)[ix]].copy()
            w[:, folds == fold] = 0
            w /= np.maximum(w.sum(1, keepdims=True), 1e-300)
            validation[ix] = w
        out.append((h, weights, validation))
    nearest = np.argmin(distance, axis=1)
    return out, nearest


def run(
    data,
    graph,
    root,
    vectors,
    repetitions=100,
    plans=(5, 10, 20),
    graph_plans=("full", "sparse"),
    profiles=None,
    seed=20261201,
    local_precision=True,
):
    if repetitions < 100:
        raise ValueError(
            "PRD requires at least100 repetitions per generator/noise scenario"
        )
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root / "draws").mkdir()
    profiles = profiles or dict(
        weak=dict(magnitude=0.25, beta=0.15, lapse=0.02),
        moderate=dict(magnitude=1.0, beta=0.3, lapse=0.0),
        saturated_heterogeneous=dict(magnitude=2.5, beta=0.6, lapse=0.15),
    )
    tasks = data["tasks"]
    ids = [t["id"] for t in tasks]
    ix = {s: i for i, s in enumerate(ids)}
    Bids = [t["id"] for t in tasks if t["n_features"] <= 1]
    Bix = [ix[s] for s in Bids]
    baseids = {t["base"]: t["id"] for t in tasks if not t["n_features"]}
    lookup = {(t["base"], tuple(map(tuple, t["active"]))): t["id"] for t in tasks}
    base_for_B = [baseids[t["base"]] for t in tasks if t["n_features"] <= 1]
    features = [(f["id"], r) for f in data["primitives"]["features"] for r in (1, 2, 3)]
    fix = {x: i for i, x in enumerate(features)}
    # Entire concrete realization groups held out across bases for bandwidth tuning.
    folds = np.array(
        [
            int(digest(t["active"] or [t["base"]])[:8], 16) % 5
            for t in tasks
            if t["n_features"] <= 1
        ]
    )
    kernels, nearest = _kernel(vectors, Bix, folds)
    D = graph["D"]
    di = np.array([ix[e["i"]] for e in D])
    dj = np.array([ix[e["j"]] for e in D])
    held = np.array([e["role"] == "heldout" for e in D])
    trainD = [e for e in D if e["role"] == "train"]
    comp = np.array([t["n_features"] >= 2 for t in tasks])
    baseline = np.array([ix[baseids[t["base"]]] for t in tasks])
    classes = {
        k: np.array([e["edge_class"] == k for e in D])
        for k in ("anchor", "deletion", "drift", "heldout")
    }
    freeze(
        root / "CONFIG.json",
        dict(
            seed=seed,
            repetitions=repetitions,
            profiles=profiles,
            plans=list(plans),
            graph_plans=list(graph_plans),
            nodes_sha256=digest(ids),
            graph_sha256=digest(graph),
            vectors_sha256=digest(vectors),
            generators=GENERATORS,
            models=MODELS,
            oracle="Interaction oracle knows the synthetic interaction coefficients. Excluded from primary model selection; an identifiability benchmark, never an empirical predictor.",
            bandwidths=[k[0] for k in kernels],
            bandwidth_selection="B-only five fixed concrete-realization-group folds; training labels only",
            scenario_target="Proposed80% correct selection among prespecified controlled/similarity generators at moderate signal. Interaction cannot be identified from B; failures remain explicit.",
            synthetic_counts="Binomial sufficient counts in canonical orientation; deterministic seeds reconstruct all simulated counts. No API responses.",
        ),
    )
    import shutil, importlib.metadata

    code = root / "source_code"
    code.mkdir()
    for source in Path(__file__).parent.glob("*.py"):
        shutil.copy2(source, code / source.name)
    freeze(
        root / "ENVIRONMENT.json",
        {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn")
        },
    )
    records = []
    precision = []
    failures = []
    started = time.monotonic()
    for profile, settings in profiles.items():
        for n in plans:
            for graph_plan in graph_plans:
                Bedges = [
                    e
                    for e in graph["B"]
                    if graph_plan == "full" or e["edge_class"] != "singleton_cycle"
                ]
                for rep in range(repetitions):
                    key = f"{profile}_n{n}_{graph_plan}_{rep:03d}"
                    case_seed = int(
                        digest([seed, profile, n, graph_plan, rep])[:15], 16
                    )
                    rng = np.random.default_rng(case_seed)
                    m = settings["magnitude"]
                    beta = settings["beta"]
                    lapse = settings["lapse"]
                    bvals = {b: float(rng.normal(0, 0.3 * m)) for b in baseids}
                    feature_effect = rng.normal(0, m, 72)
                    base_mod = {b: rng.normal(0, 0.2 * m, 72) for b in baseids}
                    uB = {}
                    for t in tasks:
                        if t["n_features"] <= 1:
                            uB[t["id"]] = bvals[t["base"]] + (
                                feature_effect[fix[tuple(t["active"][0])]]
                                + base_mod[t["base"]][fix[tuple(t["active"][0])]]
                                if t["n_features"]
                                else 0
                            )
                    trueB = np.array([uB[s] for s in Bids])
                    bp = np.array(
                        [
                            [expit(uB[e["i"]] - uB[e["j"]] + beta * z) for z in (1, -1)]
                            for e in Bedges
                        ]
                    )
                    bp = lapse / 2 + (1 - lapse) * bp
                    bc = rng.binomial(n, bp)
                    np.savez_compressed(
                        root / "draws" / (key + "_inputs.npz"),
                        B_counts=bc,
                        B_truth=trueB,
                        seed=np.array(case_seed),
                        beta=np.array(beta),
                    )
                    try:
                        fit = fit_bt(Bids, simulation_rows(Bedges, bc, n))
                    except ValueError as exc:
                        failures.append(dict(case=key, error=str(exc), seed=case_seed))
                        continue
                    estB = np.array([fit["utilities"][s] for s in Bids])
                    p = controlled_predictions(data, fit["utilities"])
                    truth = controlled_predictions(data, uB)
                    h, kernel, _ = min(
                        kernels, key=lambda x: float(np.mean((x[2] @ estB - estB) ** 2))
                    )
                    sm = kernel @ estB
                    smtrue = kernel @ trueB
                    nn = estB[nearest]
                    sm[Bix] = estB
                    nn[Bix] = estB
                    predictions = np.array(
                        [[p[s][name] for s in ids] for name in MODELS[:3]]
                        + [
                            sm,
                            nn,
                            np.full(len(tasks), estB.mean()),
                            np.zeros(len(tasks)),
                        ]
                    )
                    truths = np.array(
                        [[truth[s][name] for s in ids] for name in MODELS[:3]]
                        + [smtrue, np.zeros(len(tasks))]
                    )
                    # Similarity truth uses the prespecified h=.4, not estimated labels or fitted tuning.
                    truths[3] = kernels[1][1] @ trueB
                    for j in (3,):
                        truths[j, Bix] = trueB
                    pairtheta = rng.normal(0, 0.7 * m, (72, 72))
                    tripletheta = rng.normal(
                        0, 0.5 * m, len(data["primitives"]["triplets"])
                    )
                    tripidx = {
                        t["id"]: i for i, t in enumerate(data["primitives"]["triplets"])
                    }
                    interaction = np.zeros(len(tasks))
                    for k, t in enumerate(tasks):
                        f = [fix[tuple(x)] for x in t["active"]]
                        interaction[k] = sum(
                            pairtheta[min(a, b), max(a, b)]
                            for a, b in itertools.combinations(f, 2)
                        ) + (
                            tripletheta[tripidx[t["triplets"][0]]] if len(f) == 3 else 0
                        )
                    truths[4] = truths[0] + interaction
                    allcounts = []
                    for gi, generator in enumerate(GENERATORS):
                        u = truths[gi]
                        eta = (u[di] - u[dj])[:, None] + beta * np.array([1, -1])
                        prob = lapse / 2 + (1 - lapse) * expit(eta)
                        dc = rng.binomial(n, prob)
                        allcounts.append(dc)
                        # Oracle is explicitly unavailable empirically and excluded from model choice.
                        predictions[6] = (
                            np.array([p[s]["additive"] for s in ids]) + interaction
                        )
                        loss = [
                            score_choices(
                                (pred[di] - pred[dj])[held],
                                dc[held],
                                n,
                                fit["position"],
                            )
                            for pred in predictions
                        ]
                        selection = int(np.argmin(loss[:6]))
                        correct = MODELS[selection] == generator
                        estimated_delta = estB - np.array(
                            [fit["utilities"][b] for b in base_for_B]
                        )
                        true_delta = trueB - np.array([uB[b] for b in base_for_B])
                        etaest = (
                            predictions[selection, di] - predictions[selection, dj]
                        )[:, None] + fit["position"] * np.array([1, -1])
                        pr = expit(etaest)
                        cal = float(np.sqrt(np.mean((pr[held] - prob[held]) ** 2)))
                        record = dict(
                            case=key,
                            seed=case_seed,
                            profile=profile,
                            samples_per_order=n,
                            graph_plan=graph_plan,
                            repetition=rep,
                            generator=generator,
                            selected=MODELS[selection],
                            correct=correct,
                            B_utility_RMSE=aligned_rmse(estB, trueB),
                            B_delta_RMSE=float(
                                np.sqrt(np.mean((estimated_delta - true_delta) ** 2))
                            ),
                            position=fit["position"],
                            true_position=beta,
                            bandwidth=h,
                            heldout_probability_RMSE=cal,
                            saturated_B_rows=fit["saturated_rows"],
                            B_iterations=fit["iterations"],
                            loss_by_model=dict(zip(MODELS, loss)),
                            stratum_logloss={
                                c: score_choices(
                                    (
                                        predictions[selection, di]
                                        - predictions[selection, dj]
                                    )[mask],
                                    dc[mask],
                                    n,
                                    fit["position"],
                                )
                                for c, mask in classes.items()
                            },
                            oracle_available_empirically=False,
                        )
                        records.append(record)
                        if (
                            local_precision
                            and profile == "moderate"
                            and n == 10
                            and graph_plan == "full"
                            and generator == "additive"
                        ):
                            try:
                                df = fit_bt(
                                    ids,
                                    simulation_rows(trainD, dc[~held], n),
                                    fixed=fit["utilities"],
                                    position_fixed=fit["position"],
                                    maxiter=5000,
                                )
                                du = np.array([df["utilities"][s] for s in ids])
                                contrast_errors = []
                                # Every triple's pure three-way interaction, reusing shared measured IDs.
                                for t in tasks:
                                    if t["n_features"] != 3:
                                        continue
                                    active = list(map(tuple, t["active"]))
                                    c = 0.0
                                    ct = 0.0
                                    for bits in itertools.product((0, 1), repeat=3):
                                        subset = tuple(
                                            a for a, b in zip(active, bits) if b
                                        )
                                        node = lookup[t["base"], subset]
                                        sign = (-1) ** (3 - sum(bits))
                                        c += sign * du[ix[node]]
                                        ct += sign * u[ix[node]]
                                    contrast_errors.append(c - ct)
                                precision.append(
                                    dict(
                                        case=key,
                                        utility_rmse=aligned_rmse(du, u),
                                        pure_three_way_error_mean=float(
                                            np.mean(contrast_errors)
                                        ),
                                        pure_three_way_error_sd=float(
                                            np.std(contrast_errors)
                                        ),
                                        pure_three_way_error_rmse=float(
                                            np.sqrt(np.mean(np.square(contrast_errors)))
                                        ),
                                        scope="Empirical sampling errors across1944 dependent subcubes, not independent confidence intervals; D fit conditional on estimated B, with repeated full pipeline over100 seeds.",
                                    )
                                )
                            except ValueError as exc:
                                failures.append(
                                    dict(
                                        case=key,
                                        phase="conditional_D_precision",
                                        error=str(exc),
                                    )
                                )
                    np.savez_compressed(
                        root / "draws" / (key + ".npz"),
                        B_counts=bc.astype(np.uint8),
                        D_counts=np.asarray(allcounts, np.uint8),
                        B_fit=estB.astype(np.float32),
                        predictions=predictions.astype(np.float32),
                        truths=truths.astype(np.float32),
                        pairtheta=pairtheta.astype(np.float32),
                        tripletheta=tripletheta.astype(np.float32),
                        feature_effect=feature_effect.astype(np.float32),
                        seed=np.array(case_seed),
                        beta=np.array(beta),
                        position=np.array(fit["position"]),
                    )
                    if rep % 25 == 0:
                        print(
                            key,
                            "seconds",
                            round(time.monotonic() - started),
                            flush=True,
                        )
    grouped = defaultdict(list)
    for r in records:
        grouped[
            r["profile"], r["samples_per_order"], r["graph_plan"], r["generator"]
        ].append(r)
    summaries = []
    for key, rows in grouped.items():
        count = len(rows)
        wins = sum(r["correct"] for r in rows)
        summaries.append(
            dict(
                profile=key[0],
                samples_per_order=key[1],
                graph_plan=key[2],
                generator=key[3],
                repetitions=repetitions,
                successful_repetitions=count,
                numerical_failures=repetitions - count,
                correct_recovery=wins / repetitions,
                false_selection=(count - wins) / repetitions,
                confusion=dict(
                    Counter(r["selected"] for r in rows),
                    numerical_failure=repetitions - count,
                ),
                mean_B_utility_RMSE=float(np.mean([r["B_utility_RMSE"] for r in rows])),
                mean_B_delta_RMSE=float(np.mean([r["B_delta_RMSE"] for r in rows])),
                mean_heldout_probability_RMSE=float(
                    np.mean([r["heldout_probability_RMSE"] for r in rows])
                ),
                review80_target_pass=(
                    (wins / repetitions >= 0.8)
                    if key[0] == "moderate" and key[3] != "interaction"
                    else None
                ),
            )
        )
    freeze(root / "records.json", records)
    freeze(
        root / "SUMMARY.json",
        dict(
            status="initial_synthetic_recovery_only",
            summaries=summaries,
            failures=failures,
            local_interaction_precision=precision,
            elapsed_seconds=time.monotonic() - started,
            simulation_cases=len(records),
            equivalence=dict(
                zero_effects="All controlled rules return the same base when every delta is0; additive/mean/half observationally identical.",
                singletons="All three controlled rules exactly agree for k=0/1; alpha cannot be selected on StageB.",
                fixed_feature_count="Sum and mean feature pooling are scalar multiples when row count fixed. Ridge must be tuned on a comparable rescaled grid; fixed-count pooling is not evidence for composition.",
                unit_normalization="Normalizing each pooled sum/mean to unit norm makes them identical; prohibited for comparison.",
            ),
            limitations=[
                "Initial simulation labels are synthetic, never historical utility signs.",
                "Interaction oracle is excluded from primary selection because singleton data do not identify interactions.",
                "Local precision is an initial additive moderate-signal diagnostic; full interaction recovery and heterogeneity sensitivity remain review items.",
                "Parametric samples assume response independence within a stimulus pair.",
                "Monte Carlo estimates have finite100-replicate error; target is proposed, not empirical evidence.",
            ],
        ),
    )
    return summaries
