"""Train, validate and compare reproducible next-day demand models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lfb_demand.evaluation import (
    binary_metrics,
    positive_class_scores,
    select_f1_threshold,
)
from lfb_demand.modeling import (
    available_models,
    feature_effects,
    model_candidates,
    prepare_model_splits,
    split_xy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path("data/processed/station_daily_panel.csv"),
        help="Processed station-day panel CSV",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=available_models(),
        default=list(available_models()),
        help="Model families to compare",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _date_range(frame: pd.DataFrame) -> str:
    return f"{frame['date'].min().date()} to {frame['date'].max().date()}"


def main() -> None:
    args = parse_args()
    if not args.panel.exists():
        raise FileNotFoundError(
            f"Processed panel not found: {args.panel}. Run scripts/build_panel.py first."
        )

    panel = pd.read_csv(args.panel, parse_dates=["date"])
    train, validation, test = prepare_model_splits(panel)
    x_train, y_train = split_xy(train)
    x_validation, y_validation = split_xy(validation)
    x_test, y_test = split_xy(test)

    print("Chronological model split")
    for name, frame, target in (
        ("train", train, y_train),
        ("validation", validation, y_validation),
        ("test", test, y_test),
    ):
        print(
            f"  {name:10s} {_date_range(frame)} | rows={len(frame):,} "
            f"| high-demand rate={target.mean():.3%}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "models").mkdir(parents=True, exist_ok=True)
    result_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []

    for model_name in args.models:
        print(f"\nSelecting {model_name} configuration on validation data")
        best = None
        for candidate in model_candidates(model_name, random_state=args.random_state):
            estimator = candidate.estimator.fit(x_train, y_train)
            validation_scores = positive_class_scores(estimator, x_validation)
            validation_ap = average_precision_score(y_validation, validation_scores)
            candidate_rows.append(
                {
                    "model": model_name,
                    "candidate": candidate.name,
                    "parameters": json.dumps(candidate.parameters, sort_keys=True),
                    "validation_average_precision": validation_ap,
                }
            )
            if best is None or validation_ap > best[0]:
                best = (validation_ap, candidate, estimator, validation_scores)
            print(f"  {candidate.name}: validation AP={validation_ap:.4f}")

        _, best_candidate, best_estimator, validation_scores = best
        threshold, validation_f1 = select_f1_threshold(y_validation, validation_scores)
        print(
            f"  selected={best_candidate.name} | threshold={threshold:.4f} "
            f"| validation F1={validation_f1:.4f}"
        )

        test_scores = positive_class_scores(best_estimator, x_test)
        for split_name, frame, truth, scores in (
            ("validation", validation, y_validation, validation_scores),
            ("test", test, y_test, test_scores),
        ):
            metrics = binary_metrics(truth, scores, threshold=threshold)
            result_rows.append(
                {
                    "model": model_name,
                    "candidate": best_candidate.name,
                    "parameters": json.dumps(best_candidate.parameters, sort_keys=True),
                    "split": split_name,
                    "average_precision_lift": metrics["average_precision"] / truth.mean(),
                    "alerts_per_day": (scores >= threshold).sum() / frame["date"].nunique(),
                    **metrics,
                }
            )
            predictions = frame[["date", "station_ground"]].copy()
            predictions["actual_high_demand"] = truth.to_numpy()
            predictions["predicted_probability"] = scores
            predictions["predicted_high_demand"] = (scores >= threshold).astype("int8")
            predictions.to_csv(
                args.output_dir / f"predictions_{model_name}_{split_name}.csv",
                index=False,
            )

        joblib.dump(best_estimator, args.output_dir / "models" / f"{model_name}.joblib")
        effects = feature_effects(best_estimator)
        if not effects.empty:
            effects.to_csv(
                args.output_dir / f"feature_effects_{model_name}.csv",
                index=False,
            )
            print("  strongest feature effects")
            print(effects.head(10).round(4).to_string(index=False))

    if set(args.models) == set(available_models()):
        rule_threshold = 1.0 + 1e-12
        for split_name, frame, truth in (
            ("validation", validation, y_validation),
            ("test", test, y_test),
        ):
            rule_scores = (
                frame["lag_1"] / frame["high_demand_threshold"].clip(lower=0.5)
            ).to_numpy()
            rule_metrics = binary_metrics(
                truth,
                rule_scores,
                threshold=rule_threshold,
                probability_scores=False,
            )
            result_rows.append(
                {
                    "model": "persistence_rule",
                    "candidate": "yesterday_above_station_p90",
                    "parameters": json.dumps({"threshold": "> 1"}),
                    "split": split_name,
                    "average_precision_lift": rule_metrics["average_precision"] / truth.mean(),
                    "alerts_per_day": (rule_scores >= rule_threshold).sum() / frame["date"].nunique(),
                    **rule_metrics,
                }
            )

    comparison = pd.DataFrame(result_rows)
    candidates = pd.DataFrame(candidate_rows)
    comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)
    candidates.to_csv(args.output_dir / "validation_candidates.csv", index=False)

    display_columns = [
        "model",
        "split",
        "average_precision",
        "average_precision_lift",
        "roc_auc",
        "brier",
        "precision",
        "recall",
        "f1",
        "threshold",
        "alerts_per_day",
    ]
    print("\nModel comparison")
    print(comparison[display_columns].round(4).to_string(index=False))
    print(f"\nSaved reproducible outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
