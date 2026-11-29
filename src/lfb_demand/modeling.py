"""Reusable model definitions and leakage-safe modelling data preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lfb_demand.features import (
    add_model_features,
    add_training_target,
    chronological_split,
)


NUMERIC_FEATURES = (
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_28",
    "roll_std_28",
    "prop_fire_28",
    "prop_false_alarm_28",
    "prop_special_service_28",
)

CATEGORICAL_FEATURES = (
    "station_ground",
    "day_of_week",
    "month",
)

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "high_demand"


@dataclass(frozen=True)
class ModelCandidate:
    """One reproducible model configuration considered on validation data."""

    name: str
    parameters: dict[str, Any]
    estimator: Pipeline


def prepare_model_splits(
    panel: pd.DataFrame,
    *,
    train_end: str = "2024-12-31",
    validation_end: str = "2025-12-31",
    quantile: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the target/features and return complete chronological model frames."""
    targeted = add_training_target(panel, train_end=train_end, quantile=quantile)
    featured = add_model_features(targeted)
    complete = featured.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN]).copy()
    return chronological_split(
        complete,
        train_end=train_end,
        validation_end=validation_end,
    )


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return predictors and binary target with a stable column order."""
    missing = sorted(set([*FEATURE_COLUMNS, TARGET_COLUMN]) - set(frame.columns))
    if missing:
        raise ValueError(f"Model frame is missing columns: {missing}")
    return frame.loc[:, FEATURE_COLUMNS], frame[TARGET_COLUMN].astype("int8")


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ]
    )


def available_models() -> tuple[str, ...]:
    """Return model names supported by the current repository version."""
    return ("dummy", "logistic", "random_forest")


def model_candidates(model_name: str, *, random_state: int = 42) -> list[ModelCandidate]:
    """Return the validation candidates for one requested model family."""
    if model_name == "dummy":
        parameters = {"strategy": "prior"}
        estimator = Pipeline(
            steps=[
                ("preprocessor", _preprocessor()),
                ("classifier", DummyClassifier(**parameters)),
            ]
        )
        return [
            ModelCandidate(
                name="dummy_prior",
                parameters=parameters,
                estimator=estimator,
            )
        ]

    if model_name == "logistic":
        candidates: list[ModelCandidate] = []
        for regularisation in (0.1, 1.0):
            for class_weight in (None, "balanced"):
                parameters = {
                    "C": regularisation,
                    "class_weight": class_weight,
                    "max_iter": 1_000,
                    "solver": "liblinear",
                    "random_state": random_state,
                }
                estimator = Pipeline(
                    steps=[
                        ("preprocessor", _preprocessor()),
                        ("classifier", LogisticRegression(**parameters)),
                    ]
                )
                weight_label = "balanced" if class_weight else "unweighted"
                candidates.append(
                    ModelCandidate(
                        name=f"logistic_c_{regularisation:g}_{weight_label}",
                        parameters=parameters,
                        estimator=estimator,
                    )
                )
        return candidates

    if model_name == "random_forest":
        configurations = (
            {"max_depth": 10, "min_samples_leaf": 10, "class_weight": "balanced_subsample"},
            {"max_depth": 16, "min_samples_leaf": 10, "class_weight": "balanced_subsample"},
            {"max_depth": 16, "min_samples_leaf": 5, "class_weight": "balanced_subsample"},
            {"max_depth": None, "min_samples_leaf": 100, "class_weight": None},
        )
        candidates = []
        for configuration in configurations:
            parameters = {
                "n_estimators": 200,
                "max_features": "sqrt",
                "n_jobs": -1,
                "random_state": random_state,
                **configuration,
            }
            estimator = Pipeline(
                steps=[
                    ("preprocessor", _preprocessor()),
                    ("classifier", RandomForestClassifier(**parameters)),
                ]
            )
            candidates.append(
                ModelCandidate(
                    name=(
                        f"random_forest_depth_{parameters['max_depth']}"
                        f"_leaf_{parameters['min_samples_leaf']}"
                    ),
                    parameters=parameters,
                    estimator=estimator,
                )
            )
        return candidates

    raise ValueError(
        f"Unknown model '{model_name}'. Available models: {available_models()}"
    )


def feature_effects(estimator: Pipeline) -> pd.DataFrame:
    """Return coefficients or tree importances using transformed feature names."""
    preprocessor = estimator.named_steps["preprocessor"]
    classifier = estimator.named_steps["classifier"]
    names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "coef_"):
        effects = np.asarray(classifier.coef_).reshape(-1)
        effect_type = "coefficient"
    elif hasattr(classifier, "feature_importances_"):
        effects = np.asarray(classifier.feature_importances_).reshape(-1)
        effect_type = "importance"
    else:
        return pd.DataFrame(columns=["feature", "effect", "absolute_effect", "effect_type"])

    if len(names) != len(effects):
        raise AssertionError("Feature names and model effects do not have equal length.")
    table = pd.DataFrame(
        {
            "feature": names,
            "effect": effects,
            "absolute_effect": np.abs(effects),
            "effect_type": effect_type,
        }
    )
    return table.sort_values("absolute_effect", ascending=False, kind="stable").reset_index(
        drop=True
    )
