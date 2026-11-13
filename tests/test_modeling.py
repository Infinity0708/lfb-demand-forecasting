import pandas as pd

from lfb_demand.modeling import available_models, model_candidates, split_xy


def test_dummy_model_is_available_and_can_fit() -> None:
    rows = 4
    frame = pd.DataFrame(
        {
            "incidents_lag_1": [0, 1, 0, 2],
            "incidents_lag_7": [0, 0, 1, 1],
            "incidents_lag_14": [0, 0, 0, 1],
            "incidents_lag_28": [0, 0, 0, 0],
            "incidents_roll_mean_7": [0.1, 0.2, 0.3, 0.4],
            "incidents_roll_std_7": [0.1, 0.1, 0.2, 0.2],
            "incidents_roll_mean_28": [0.2, 0.2, 0.3, 0.3],
            "incidents_roll_std_28": [0.1, 0.2, 0.2, 0.3],
            "fire_share_lag_1": [0.0, 1.0, 0.0, 0.5],
            "false_alarm_share_lag_1": [0.0, 0.0, 1.0, 0.5],
            "special_service_share_lag_1": [0.0, 0.0, 0.0, 0.0],
            "is_weekend": [0, 0, 1, 1],
            "station_ground": ["Alpha", "Alpha", "Beta", "Beta"],
            "day_of_week": [0, 1, 5, 6],
            "month": [1, 1, 1, 1],
            "high_demand": [0, 1, 0, 1],
        }
    )
    features, target = split_xy(frame)
    candidate = model_candidates("dummy")[0]

    fitted = candidate.estimator.fit(features, target)

    assert available_models() == ("dummy", "logistic", "random_forest")
    assert fitted.predict_proba(features).shape == (rows, 2)


def test_logistic_grid_contains_weighted_and_unweighted_candidates() -> None:
    candidates = model_candidates("logistic", random_state=7)

    assert len(candidates) == 4
    assert {candidate.parameters["C"] for candidate in candidates} == {0.1, 1.0}
    assert {candidate.parameters["class_weight"] for candidate in candidates} == {
        None,
        "balanced",
    }


def test_random_forest_grid_is_small_and_reproducible() -> None:
    candidates = model_candidates("random_forest", random_state=7)

    assert len(candidates) == 3
    assert {candidate.parameters["max_depth"] for candidate in candidates} == {10, 16}
    assert {candidate.parameters["min_samples_leaf"] for candidate in candidates} == {
        5,
        10,
    }
    assert {candidate.parameters["random_state"] for candidate in candidates} == {7}
