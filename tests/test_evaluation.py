import numpy as np

from lfb_demand.evaluation import binary_metrics, select_f1_threshold


def test_validation_threshold_and_metrics_are_consistent() -> None:
    truth = np.array([0, 0, 1, 1])
    scores = np.array([0.05, 0.30, 0.60, 0.90])

    threshold, best_f1 = select_f1_threshold(truth, scores)
    metrics = binary_metrics(truth, scores, threshold=threshold)

    assert best_f1 == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["true_positive"] == 2
    assert metrics["false_positive"] == 0
