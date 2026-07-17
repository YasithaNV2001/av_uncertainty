"""Evaluation metrics: accuracy, ECE + reliability diagram data,
accuracy-rejection curve, coverage at a target accuracy, and OOD
detection AUROC/AUPR."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score


def _to_numpy(x):
    return x.numpy() if torch.is_tensor(x) else np.asarray(x)


def accuracy(preds, labels):
    preds = _to_numpy(preds)
    labels = _to_numpy(labels)
    return float((preds == labels).mean())


def expected_calibration_error(probs, labels, n_bins=15):
    """Returns (ece, bin_data) where bin_data is a list of dicts suitable for
    plotting a reliability diagram."""
    conf_t, preds_t = probs.max(dim=1)
    confidences = conf_t.numpy()
    correct = (preds_t.numpy() == _to_numpy(labels)).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confidences)
    ece = 0.0
    bin_data = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(correct[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (count / n) * abs(bin_acc - bin_conf)
        else:
            bin_acc = 0.0
            bin_conf = float((lo + hi) / 2)
        bin_data.append({
            "bin_lo": float(lo), "bin_hi": float(hi),
            "count": count, "accuracy": bin_acc, "confidence": bin_conf,
        })
    return float(ece), bin_data


def accuracy_rejection_curve(preds, labels, uncertainty, fractions=None):
    """Sort by uncertainty ascending, sweep the rejected fraction 0 -> 0.5,
    report accuracy on the retained (lowest-uncertainty) subset."""
    if fractions is None:
        fractions = np.linspace(0.0, 0.5, 11)
    uncertainty = _to_numpy(uncertainty)
    preds = _to_numpy(preds)
    labels = _to_numpy(labels)

    order = np.argsort(uncertainty)
    correct = (preds == labels)[order]
    n = len(order)

    curve = []
    for frac in fractions:
        keep_n = max(1, int(round(n * (1 - frac))))
        acc = float(correct[:keep_n].mean())
        curve.append({
            "rejection_fraction": float(frac),
            "retained_accuracy": acc,
            "n_retained": keep_n,
        })
    return curve


def threshold_at_accuracy(preds, labels, uncertainty, target_accuracy=0.95):
    """Largest uncertainty threshold such that predictions with uncertainty
    below it reach >= target_accuracy. Returns (threshold, coverage)."""
    uncertainty = _to_numpy(uncertainty)
    preds = _to_numpy(preds)
    labels = _to_numpy(labels)

    order = np.argsort(uncertainty)
    correct = (preds == labels)[order]
    sorted_unc = uncertainty[order]
    n = len(order)

    cum_correct = np.cumsum(correct)
    best_k, best_coverage = 0, 0.0
    for k in range(1, n + 1):
        acc_k = cum_correct[k - 1] / k
        if acc_k >= target_accuracy and (k / n) > best_coverage:
            best_k, best_coverage = k, k / n

    if best_k == 0:
        return float(sorted_unc[0]), 0.0
    threshold = float(sorted_unc[best_k - 1])
    return threshold, float(best_coverage)


def coverage_at_accuracy(preds, labels, uncertainty, target_accuracy=0.95):
    """Coverage (retained fraction) achievable on this same set at the given
    target accuracy, sorting by uncertainty ascending."""
    _, coverage = threshold_at_accuracy(preds, labels, uncertainty, target_accuracy)
    return coverage


def apply_threshold(preds, labels, uncertainty, threshold):
    """Apply a pre-computed uncertainty threshold (e.g. tuned on a validation
    set) to a new set. Returns (coverage, retained_accuracy)."""
    uncertainty = _to_numpy(uncertainty)
    preds = _to_numpy(preds)
    labels = _to_numpy(labels)

    keep = uncertainty <= threshold
    coverage = float(keep.mean())
    if keep.sum() == 0:
        return coverage, 0.0
    retained_accuracy = float((preds[keep] == labels[keep]).mean())
    return coverage, retained_accuracy


def ood_detection_metrics(id_uncertainty, ood_uncertainty):
    """AUROC/AUPR using the uncertainty score to separate ID (label 0) from
    OOD (label 1) -- higher uncertainty should indicate OOD."""
    id_u = _to_numpy(id_uncertainty)
    ood_u = _to_numpy(ood_uncertainty)
    scores = np.concatenate([id_u, ood_u])
    y_true = np.concatenate([np.zeros_like(id_u), np.ones_like(ood_u)])
    auroc = float(roc_auc_score(y_true, scores))
    aupr = float(average_precision_score(y_true, scores))
    return {"auroc": auroc, "aupr": aupr}
