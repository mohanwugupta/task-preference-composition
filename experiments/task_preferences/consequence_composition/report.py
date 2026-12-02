"""Initial synthetic recovery report and exportable figures, never empirical claims."""

from pathlib import Path
from collections import Counter
import numpy as np
from .common import read, csv_write, freeze


def run(artifacts, document):
    artifacts = Path(artifacts)
    out = artifacts / "recovery_report"
    out.mkdir(parents=True, exist_ok=False)
    data = read(artifacts / "recovery_v2/SUMMARY.json")
    rows = data["summaries"]
    records = read(artifacts / "recovery_v2/records.json")
    A = read(artifacts / "stage_a_recovery_v2/SUMMARY.json")
    default = [
        r
        for r in rows
        if r["profile"] == "moderate"
        and r["samples_per_order"] == 10
        and r["graph_plan"] == "full"
    ]
    precision = data["local_interaction_precision"]
    rmse = np.array([r["pure_three_way_error_rmse"] for r in precision])
    Berr = default[0]["mean_B_delta_RMSE"]
    csv_write(out / "recovery_by_scenario.csv", rows)
    csv_write(out / "local_precision_summary.csv", precision)
    text = [
        "# Initial model recovery — synthetic only",
        "",
        "The authoritative main run is recovery_v2. It contains9,000 generator cases:100 per generator ×3 noise/magnitude profiles ×3 repetition plans ×2 B graph densities. All1,800 B fits converged after increasing the optimizer iteration ceiling without changing the objective, regularizer, graphs, seeds or scientific hypotheses. All100 default moderate additive D precision fits converged. The first400-iteration candidate is preserved as recovery_v1:590 numerical failures and only6,050 scored generator cases; its conditional percentages are not acceptance evidence.",
        "",
        "The moderate/default scenarios yield:",
        "",
        "|True generator|Correct selections /100|Selected-family counts|",
        "|---|---:|---|",
    ]
    for r in default:
        text.append(
            f"|{r['generator']}|{r['correct_recovery']*100:.0f}|{r['confusion']}|"
        )
    text += [
        "",
        "The four prespecified identifiable primary families meet the proposed80% review target at10/order with the full B graph. This is evidence under these synthetic scenarios, not empirical validation of stimuli or an assertion about the model’s internal utility. Interaction coefficients are unidentifiable from B; the interaction oracle knows the generating coefficients, is logged only as a benchmark, and is excluded from selection. Interaction row percentages cannot establish a failure to recover a model that was not estimable in the primary bank. A composition-trained secondary analysis remains necessary.",
        "",
        "|Responses per order|B graph|Additive|Normalized|Mean|Similarity|Delta RMSE|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for n in (5, 10, 20):
        for g in ("full", "sparse"):
            r = [
                r
                for r in rows
                if r["profile"] == "moderate"
                and r["samples_per_order"] == n
                and r["graph_plan"] == g
            ]
            d = {x["generator"]: x for x in r}
            text.append(
                f"|{n}|{g}|{100*d['additive']['correct_recovery']:.0f}%|{100*d['normalized_half']['correct_recovery']:.0f}%|{100*d['incremental_mean']['correct_recovery']:.0f}%|{100*d['similarity']['correct_recovery']:.0f}%|{r[0]['mean_B_delta_RMSE']:.3f}|"
            )
    text += [
        "",
        "The sparse alternative removes B’s432 singleton-cycle edges while retaining every stimulus and all432 own-base anchors plus15 baseline bridges. Five/order and sparse B often favor averaging when the true rule is additive or normalized. This is a measurement-error/model-selection problem; it does not justify downselecting tasks. Uniform20/order improves recovery but uses nearly the entire20USD proxy budget before semantic generation and smoke tests. Proposed solution: review default10/order, or simulate a separately frozen reallocation toward singleton precision before changing allocation. No new schedule is silently substituted.",
        "",
        f"At default moderate full B, average baseline-centered singleton RMSE is{Berr:.3f} logits. Conditional D utility RMSE averages{np.mean([r['utility_rmse'] for r in precision]):.3f}. Across100 full-pipeline repeated seeds, pure three-way error RMSE averages{rmse.mean():.3f} logits (across-seed2.5/50/97.5% quantiles{np.quantile(rmse,[.025,.5,.975]).round(3).tolist()}). A rough1.96×RMSE planning scale is{1.96*rmse.mean():.3f} logits; this is not an estimated95% confidence interval or validated coverage. The proposed1-logit interval half-width therefore needs further scrutiny. All194,400 local contrasts and200 full B/D fits are retained in precision_replay_v1, with no-position and joint-D sensitivity fits. Shared subcube corners are dependent.",
        "",
        "Independent A graph recovery includes100 seeds at each of three magnitudes (300 cases); all training edges exclude the independently reserved255 pairs. Mean outcome utility RMSE by magnitude: "
        + ", ".join(
            f"{m}: {np.mean([r['utility_rmse'] for r in A['records'] if r['magnitude']==m]):.3f}"
            for m in (0.25, 1.0, 2.5)
        )
        + ". The original source Thurstonian estimator and no-position BT are exercised on one moderate A case, with full source parameters/log retained. This is a numerical integration sensitivity, not a100-replicate source-estimator robustness study.",
        "",
        "A separate100-seed zero-effect scenario (equivalence_v1;500 labeled generator cases) makes all five population generators identical. Any different fitted-family selections reflect finite measurement error and pipeline behavior, not recoverable true family identity. Fixed-count feature sum/mean equivalence and unit-normalization equivalence also have known-answer tests.",
        "",
        "Weak and saturated heterogeneous scenarios, calibration error, response-weighted losses by D stratum, saturated B rows, bandwidth choices and complete confusion matrices are retained in recovery_by_scenario.csv and records.json. The saturated scenario mixes15% lapse responses with high magnitudes and position bias; it intentionally violates a single-scale BT generator. Do not report the moderate pass as universal success. No thresholds were tuned using empirical composition data.",
        "",
        "The simulation uses independent binomial counts per orientation with common B data across generators. Generated B feature coefficients, base heterogeneity, position terms, pair/triple interactions, predictions, truth arrays, raw synthetic sufficient counts and case seeds are saved. Counts are synthetic, not API replies. Cases are finite100-replicate Monte Carlo estimates; each includes actual full graph support. Parameter resampling is a planning scenario, not a population model for the6 bases or12 triplets.",
        "",
        "Initial limitations still requiring review: full interaction/nonlinear secondary-family recovery; calibrated interval coverage under interactions/heterogeneity; chosen empirical semantic/static arms; drift acceptance margins; exact native tokenizer/cap; and human semantic/visual stimulus review. The available computational bank receives an end-to-end synthetic smoke/freeze, while the main confusion study compares controlled rules/kernel/nearest/mean and the labeled oracle. It does not establish recovery across every pending generated semantic representation.",
    ]
    Path(document).write_text("\n".join(text) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["additive", "normalized_half", "incremental_mean", "similarity"]
    labels = ["Additive", "Normalized", "Mean", "Similarity"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(3)
    width = 0.18
    for k, name in enumerate(names):
        values = [
            next(
                r["correct_recovery"]
                for r in rows
                if r["profile"] == "moderate"
                and r["samples_per_order"] == n
                and r["graph_plan"] == "full"
                and r["generator"] == name
            )
            for n in (5, 10, 20)
        ]
        ax.bar(x + (k - 1.5) * width, values, width, label=labels[k])
    ax.axhline(0.8, color="black", linestyle="--", label="Proposed 80% target")
    ax.set(
        xticks=x,
        xticklabels=["5", "10", "20"],
        xlabel="Independent responses per order",
        ylabel="Correct family selection /100 seeds",
        ylim=(0, 1.12),
        title="Synthetic recovery • full singleton graph • moderate signal",
    )
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(out / ("recovery_sampling." + suffix), dpi=160)
    plt.close(fig)
    choices = [
        "additive",
        "normalized_half",
        "incremental_mean",
        "similarity",
        "nearest_neighbor",
        "training_mean",
    ]
    matrix = np.array([[r["confusion"].get(c, 0) for c in choices] for r in default])
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
    ax.set(
        xticks=range(6),
        xticklabels=[
            "Additive",
            "Normalized",
            "Mean",
            "Similarity",
            "Nearest",
            "Train mean",
        ],
        yticks=range(5),
        yticklabels=["Additive", "Normalized", "Mean", "Similarity", "Interaction*"],
        xlabel="Selected estimable model",
        ylabel="Synthetic generator",
        title="Default moderate recovery • counts out of 100",
    )
    for i in range(5):
        for j in range(6):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > 55 else "black",
            )
    fig.colorbar(im, ax=ax, label="Seeds")
    fig.text(
        0.03,
        0.02,
        "*Interaction is not an estimable B-only family; oracle excluded.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for suffix in ("png", "svg"):
        fig.savefig(out / ("recovery_confusion." + suffix), dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rmse, bins=12, color="#247b8d")
    ax.set(
        xlabel="Pure three-way interaction error RMSE (logits)",
        ylabel="Full-pipeline seeds",
        title="Synthetic additive truth • local precision at10/order",
    )
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(out / ("local_interaction_precision." + suffix), dpi=160)
    plt.close(fig)
    calibration(artifacts, out)
    freeze(
        out / "REPORT_SCOPE.json",
        dict(
            empirical=False,
            source="recovery_v2",
            main_generator_cases=9000,
            outcome_cases=300,
            equivalent_generator_cases=500,
            paid_calls=0,
            figures="Synthetic planning diagnostics; numerical source CSVs retained",
        ),
    )


def calibration(artifacts, out):
    from scipy.special import expit
    from .design import inventory, graphs
    import matplotlib.pyplot as plt

    artifacts = Path(artifacts)
    out = Path(out)
    data = inventory()
    graph = graphs(data)
    ix = {t["id"]: i for i, t in enumerate(data["tasks"])}
    held = [e for e in graph["D"] if e["role"] == "heldout"]
    mask = np.array([e["role"] == "heldout" for e in graph["D"]])
    i = np.array([ix[e["i"]] for e in held])
    j = np.array([ix[e["j"]] for e in held])
    total = np.zeros(10)
    forecast = np.zeros(10)
    observed = np.zeros(10)
    truth = np.zeros(10)
    for rep in range(100):
        a = np.load(
            artifacts / "recovery_v2/draws" / f"moderate_n10_full_{rep:03d}.npz",
            allow_pickle=False,
        )
        pred = a["predictions"][0]
        true = a["truths"][0]
        p = expit(
            (pred[i] - pred[j])[:, None] + float(a["position"]) * np.array([1, -1])
        )
        pt = expit((true[i] - true[j])[:, None] + float(a["beta"]) * np.array([1, -1]))
        wins = a["D_counts"][0][mask]
        bins = np.minimum((p.ravel() * 10).astype(int), 9)
        total += np.bincount(bins, minlength=10)
        forecast += np.bincount(bins, weights=p.ravel(), minlength=10)
        observed += np.bincount(bins, weights=wins.ravel() / 10, minlength=10)
        truth += np.bincount(bins, weights=pt.ravel(), minlength=10)
    csv_write(
        out / "synthetic_calibration.csv",
        [
            dict(
                bin=k,
                oriented_edges=int(total[k]),
                mean_forecast=forecast[k] / total[k],
                synthetic_observed_fraction=observed[k] / total[k],
                known_truth_probability=truth[k] / total[k],
            )
            for k in range(10)
        ],
    )
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax.plot(
        forecast / total, observed / total, "o-", label="Synthetic response fractions"
    )
    ax.plot(
        forecast / total, truth / total, "x--", label="Known generator probabilities"
    )
    ax.set(
        xlabel="Frozen additive choice forecast",
        ylabel="Probability / response fraction",
        title="Synthetic calibration • moderate additive truth",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(out / ("synthetic_calibration." + suffix), dpi=160)
    plt.close(fig)
