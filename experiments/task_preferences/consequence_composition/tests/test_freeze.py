import pytest
from ..design import inventory, graphs
from ..composition import (
    controlled_predictions,
    contrasts,
    freeze_predictions,
    require_composition_freeze,
)
from ..execution import authorize_live


def test_known_sum_mean_and_pure_three_way():
    values = {
        (): 0,
        ("a",): 2,
        ("b",): 3,
        ("c",): 4,
        ("a", "b"): 6,
        ("a", "c"): 8,
        ("b", "c"): 10,
        ("a", "b", "c"): 20,
    }
    result = contrasts(values, ("a", "b", "c"))
    assert result["pure_three_way"] == 5
    assert result["additive_residual"] == 11
    assert result["pair_interactions_sum"] == 6


def test_singleton_only_prediction_and_synthetic_gate(tmp_path):
    data = inventory()
    g = graphs(data)
    values = {
        t["id"]: float(t["n_features"]) for t in data["tasks"] if t["n_features"] <= 1
    }
    predictions = controlled_predictions(data, values)
    assert len(predictions) == 4164
    for task in data["tasks"]:
        p = predictions[task["id"]]
        assert p["additive"] == task["n_features"]
        if task["n_features"] > 0:
            assert p["incremental_mean"] == 1
    with pytest.raises(ValueError):
        controlled_predictions(
            data,
            {
                **values,
                next(t["id"] for t in data["tasks"] if t["n_features"] == 2): 99,
            },
        )
    with pytest.raises(PermissionError):
        freeze_predictions(
            tmp_path,
            data,
            g,
            dict(utilities=values, position=0, scope="synthetic"),
            {},
            empirical=True,
        )
    with pytest.raises(PermissionError):
        require_composition_freeze(tmp_path)


def test_initial_checkpoint_never_spends():
    with pytest.raises(PermissionError):
        authorize_live({"live_enabled": True, "approved_budget_usd": 1000}, stage="D")


def test_additional_model_predictions_require_b_only_training_and_all_nodes(tmp_path):
    from ..composition import freeze_predictions

    data = inventory()
    graph = graphs(data)
    ids = [t["id"] for t in data["tasks"]]
    B = {t["id"]: 0.0 for t in data["tasks"] if t["n_features"] <= 1}
    fit = dict(utilities=B, position=0.0)
    model = dict(
        predictions={s: 0.0 for s in ids},
        training_ids=list(B),
        parameters={"bandwidth": 0.4},
    )
    freeze_predictions(
        tmp_path / "ok", data, graph, fit, {}, additional_models={"kernel": model}
    )
    bad = dict(model, training_ids=ids)
    with pytest.raises(ValueError):
        freeze_predictions(
            tmp_path / "bad", data, graph, fit, {}, additional_models={"kernel": bad}
        )
