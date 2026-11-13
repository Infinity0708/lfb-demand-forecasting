"""Leakage-safe target, calendar and historical feature construction."""

from __future__ import annotations

import numpy as np
import pandas as pd


COUNT_COLUMNS = (
    "daily_incidents",
    "fire_incidents",
    "false_alarm_incidents",
    "special_service_incidents",
)


def add_training_target(
    panel: pd.DataFrame,
    *,
    train_end: str | pd.Timestamp = "2024-12-31",
    quantile: float = 0.90,
) -> pd.DataFrame:
    """Apply a station-specific high-demand threshold learned from training only."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1.")

    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    cutoff = pd.Timestamp(train_end).normalize()
    training = frame.loc[frame["date"].le(cutoff)]
    if training.empty:
        raise ValueError("No observations fall in the requested training period.")

    thresholds = training.groupby("station_ground")["daily_incidents"].quantile(quantile)
    frame["high_demand_threshold"] = frame["station_ground"].map(thresholds)
    if frame["high_demand_threshold"].isna().any():
        missing_stations = sorted(
            frame.loc[frame["high_demand_threshold"].isna(), "station_ground"].unique()
        )
        raise ValueError(f"No training threshold is available for: {missing_stations}")

    frame["high_demand"] = (
        frame["daily_incidents"].gt(frame["high_demand_threshold"]).astype("int8")
    )
    return frame


def add_model_features(
    targeted_panel: pd.DataFrame,
    *,
    lags: tuple[int, ...] = (1, 7, 14, 28),
    rolling_windows: tuple[int, ...] = (7, 28),
) -> pd.DataFrame:
    """Construct predictors that are known before each target day begins."""
    frame = targeted_panel.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    frame = frame.sort_values(["station_ground", "date"], kind="stable").reset_index(drop=True)

    frame["day_of_week"] = frame["date"].dt.dayofweek.astype("int8")
    frame["month"] = frame["date"].dt.month.astype("int8")
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype("int8")

    station_counts = frame.groupby("station_ground", sort=False)["daily_incidents"]
    for lag in lags:
        if lag < 1:
            raise ValueError("Every lag must be at least one day.")
        frame[f"incidents_lag_{lag}"] = station_counts.shift(lag)

    for window in rolling_windows:
        if window < 2:
            raise ValueError("Rolling windows must contain at least two days.")
        frame[f"incidents_roll_mean_{window}"] = frame.groupby(
            "station_ground", sort=False
        )["daily_incidents"].transform(
            lambda values: values.shift(1).rolling(window, min_periods=window).mean()
        )
        frame[f"incidents_roll_std_{window}"] = frame.groupby(
            "station_ground", sort=False
        )["daily_incidents"].transform(
            lambda values: values.shift(1).rolling(window, min_periods=window).std()
        )

    denominator = frame["daily_incidents"].replace(0, np.nan)
    share_sources = {
        "fire_incidents": "fire_share_lag_1",
        "false_alarm_incidents": "false_alarm_share_lag_1",
        "special_service_incidents": "special_service_share_lag_1",
    }
    for source_column, output_column in share_sources.items():
        if source_column not in frame:
            raise ValueError(f"Missing composition column: {source_column}")
        current_share = frame[source_column].div(denominator).fillna(0.0)
        frame[output_column] = current_share.groupby(frame["station_ground"]).shift(1)

    return frame


def chronological_split(
    frame: pd.DataFrame,
    *,
    train_end: str | pd.Timestamp = "2024-12-31",
    validation_end: str | pd.Timestamp = "2025-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return chronological train, validation and final test frames."""
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise").dt.normalize()
    train_cutoff = pd.Timestamp(train_end).normalize()
    validation_cutoff = pd.Timestamp(validation_end).normalize()
    if validation_cutoff <= train_cutoff:
        raise ValueError("validation_end must be later than train_end.")

    train = data.loc[data["date"].le(train_cutoff)].copy()
    validation = data.loc[
        data["date"].gt(train_cutoff) & data["date"].le(validation_cutoff)
    ].copy()
    test = data.loc[data["date"].gt(validation_cutoff)].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("The chronological split produced an empty period.")
    if not train["date"].max() < validation["date"].min() <= validation["date"].max() < test["date"].min():
        raise AssertionError("Chronological split dates overlap or are out of order.")
    return train, validation, test

