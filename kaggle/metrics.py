# metrics.py – compute_metrics của nhóm (dkt-*.ipynb, ô 11); chỉ đổi ngưỡng sang >=
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, mean_squared_error, roc_auc_score)
 
 
def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.clip(np.digitize(y_prob, bins[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)
 
 
def compute_metrics(y_true, y_pred, threshold=0.5, n_bins=10):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(float)
    y_bin = (y_pred >= threshold).astype(int)
    both = len(np.unique(y_true)) > 1          # như nhóm: tập con chỉ có một lớp
    return {"auc": roc_auc_score(y_true, y_pred) if both else 0.5,
            "acc": accuracy_score(y_true, y_bin),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "brier": brier_score_loss(y_true, y_pred),
            "ece": expected_calibration_error(y_true, y_pred, n_bins),
            "auprc_wrong": (average_precision_score(1 - y_true, 1 - y_pred) if both
                            else float((1 - y_true).mean())),
            "f1_wrong": f1_score(1 - y_true, 1 - y_bin, zero_division=0)}
