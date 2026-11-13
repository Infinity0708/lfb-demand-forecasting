import pandas as pd

from lfb_demand.features import add_model_features, add_training_target


def _panel(values: list[int]) -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=len(values), freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "station_ground": "Alpha",
            "daily_incidents": values,
            "fire_incidents": values,
            "false_alarm_incidents": 0,
            "special_service_incidents": 0,
        }
    )


def test_target_threshold_is_learned_from_training_only() -> None:
    panel = _panel([0, 1, 2, 3, 100])
    first = add_training_target(panel, train_end="2022-01-04", quantile=0.5)

    changed_future = panel.copy()
    changed_future.loc[changed_future["date"].eq(pd.Timestamp("2022-01-05")), "daily_incidents"] = 10_000
    second = add_training_target(changed_future, train_end="2022-01-04", quantile=0.5)

    assert first["high_demand_threshold"].iloc[0] == second["high_demand_threshold"].iloc[0]
    assert first["high_demand_threshold"].iloc[0] == 1.5


def test_lag_one_never_uses_target_day_count() -> None:
    targeted = add_training_target(_panel([2, 5, 9, 4]), train_end="2022-01-03", quantile=0.5)
    featured = add_model_features(targeted, lags=(1,), rolling_windows=(2,))

    assert pd.isna(featured.loc[0, "incidents_lag_1"])
    assert featured.loc[1, "incidents_lag_1"] == 2
    assert featured.loc[2, "incidents_lag_1"] == 5
    assert featured.loc[3, "incidents_roll_mean_2"] == 7

