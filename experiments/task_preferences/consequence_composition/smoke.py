"""End-to-end computational bank and full prediction freeze on synthetic B only."""

from pathlib import Path
import numpy as np
from .common import freeze
from .models import primary_bank, SEMANTIC_PROMPTS
from .composition import freeze_predictions
from .design import inventory, graphs


def run(root, cache, draw):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    data = inventory()
    graph = graphs(data)
    arr = np.load(draw, allow_pickle=False)
    B = [t["id"] for t in data["tasks"] if t["n_features"] <= 1]
    u = dict(zip(B, arr["B_fit"].astype(float)))
    fit = dict(
        utilities=u,
        position=float(arr["position"]),
        scope="synthetic_only",
        source_draw=str(draw),
    )
    bank = primary_bank(data, cache, u)
    freeze(root / "AVAILABLE_BANK_SYNTHETIC.json", bank)
    freeze(
        root / "SEMANTIC_PROMPT_DRAFTS.json",
        dict(
            prompts=SEMANTIC_PROMPTS,
            source_C8_template=(
                Path(__file__).parent / "prompts/C8_source.txt"
            ).read_text(),
            C8_independent_runs=2,
            C8_features_per_run="up to8; no padding",
            approved=False,
            api_calls=0,
        ),
    )
    models = {}
    for name, pred in bank["predictions"].items():
        allpred = dict(u)
        allpred.update(dict(zip(bank["test_ids"], pred)))
        models[name] = dict(
            predictions=allpred, training_ids=B, parameters=bank["parameters"][name]
        )
    # B-fit uncertainty remains in raw synthetic fit array; no composition labels input.
    freeze(root / "MODEL_PARAMETERS.json", models)
    freeze(root / "SYNTHETIC_B_FIT.json", fit)
    freeze_predictions(
        root / "freeze",
        data,
        graph,
        fit,
        dependencies={"synthetic_draw": str(draw)},
        additional_models=models,
    )
    print(
        "Synthetic model bank and full prediction freeze complete; no empirical authorization.",
        flush=True,
    )
