"""
evaluation.py
~~~~~~~~~~~~~
Clinical and statistical evaluation metrics for TSCT.

Follows §9.1 (evaluation metrics) and §13.1 (statistical significance testing)
of the TSCT technical description.

Key functions:
  - segment_metrics   : sensitivity, specificity, accuracy, AUROC, PPV/NPV, F1
  - event_metrics     : event sensitivity, FDR/h, mean detection latency
  - bootstrap_ci      : 95% patient-level confidence intervals
  - wilcoxon_holm     : paired Wilcoxon + Cohen's d + Holm correction
  - confusion_matrix_report : formatted confusion matrix
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as spstats
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    classification_report,
    f1_score,
)


# ---------------------------------------------------------------------------
# Segment-level metrics
# ---------------------------------------------------------------------------

def segment_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
    pos_label: int = 1,
) -> Dict[str, float]:
    """
    Compute standard segment-level classification metrics.

    Parameters
    ----------
    y_true  : ndarray, shape (N,) — ground truth binary labels {0, 1}
    y_pred  : ndarray, shape (N,) — predicted binary labels
    y_score : ndarray, shape (N,) or None — decision scores for AUROC
    pos_label : positive class label (default 1)

    Returns
    -------
    dict with keys: sensitivity, specificity, accuracy, ppv, npv, f1, auroc
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn + 1e-12)
    specificity = tn / (tn + fp + 1e-12)
    accuracy    = (tp + tn) / (tp + tn + fp + fn + 1e-12)
    ppv = tp / (tp + fp + 1e-12)
    npv = tn / (tn + fn + 1e-12)
    f1  = f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)

    result = {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "accuracy":    float(accuracy),
        "ppv":         float(ppv),
        "npv":         float(npv),
        "f1":          float(f1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }

    if y_score is not None:
        try:
            result["auroc"] = float(roc_auc_score(y_true, y_score))
        except Exception:
            result["auroc"] = float("nan")
    else:
        result["auroc"] = float("nan")

    return result


# ---------------------------------------------------------------------------
# Event-level metrics
# ---------------------------------------------------------------------------

def event_metrics(
    true_events: List[Tuple[float, float]],
    predicted_events: List[Tuple[float, float]],
    total_hours: float,
    overlap_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Compute event-level seizure detection metrics.

    An event is TP if there is >=overlap_threshold Jaccard overlap between
    a predicted event and any true event (standard clinical scoring, §9.1.1).

    Parameters
    ----------
    true_events : list of (onset, offset) in seconds
    predicted_events : list of (onset, offset) in seconds
    total_hours : float — total recording duration for FDR computation
    overlap_threshold : float in [0, 1] (default 0.5)

    Returns
    -------
    dict with keys: event_sensitivity, detected, total, false_alarms, fdr_per_hour,
                    mean_latency_sec
    """
    n_true = len(true_events)
    detected_flags = [False] * n_true
    false_alarms = 0
    latencies: List[float] = []

    for pred_onset, pred_offset in predicted_events:
        matched = False
        for j, (true_onset, true_offset) in enumerate(true_events):
            intersection = max(0.0, min(pred_offset, true_offset) - max(pred_onset, true_onset))
            union = max(pred_offset, true_offset) - min(pred_onset, true_onset)
            jaccard = intersection / (union + 1e-12)
            if jaccard >= overlap_threshold:
                if not detected_flags[j]:
                    detected_flags[j] = True
                    latency = max(0.0, pred_onset - true_onset)
                    latencies.append(latency)
                matched = True
                break
        if not matched:
            false_alarms += 1

    n_detected = sum(detected_flags)
    event_sensitivity = n_detected / (n_true + 1e-12)
    fdr_per_hour = false_alarms / (total_hours + 1e-12)
    mean_latency = float(np.mean(latencies)) if latencies else float("nan")

    return {
        "event_sensitivity": float(event_sensitivity),
        "detected":          int(n_detected),
        "total":             int(n_true),
        "false_alarms":      int(false_alarms),
        "fdr_per_hour":      float(fdr_per_hour),
        "mean_latency_sec":  mean_latency,
    }


def predictions_to_events(
    predictions: np.ndarray,
    timestamps: np.ndarray,
    step_sec: float = 1.0,
    positive_label: int = 1,
    min_gap_sec: float = 5.0,
) -> List[Tuple[float, float]]:
    """
    Convert a binary prediction sequence to a list of (onset, offset) events.
    Adjacent positive windows are merged; gaps < min_gap_sec are also merged.

    Parameters
    ----------
    predictions : ndarray, shape (N,) of int
    timestamps  : ndarray, shape (N,) in seconds
    step_sec    : float — window step size
    positive_label : int
    min_gap_sec : float — merge detections separated by < this interval

    Returns
    -------
    list of (onset_sec, offset_sec)
    """
    events: List[Tuple[float, float]] = []
    in_event = False
    event_onset = 0.0

    for i, (pred, ts) in enumerate(zip(predictions, timestamps)):
        if pred == positive_label and not in_event:
            event_onset = float(ts)
            in_event = True
        elif pred != positive_label and in_event:
            event_offset = float(timestamps[i - 1]) + step_sec
            if events and (event_onset - events[-1][1]) < min_gap_sec:
                events[-1] = (events[-1][0], event_offset)
            else:
                events.append((event_onset, event_offset))
            in_event = False

    if in_event:
        events.append((event_onset, float(timestamps[-1]) + step_sec))

    return events


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    metric_values: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap confidence interval for a per-subject metric.

    Parameters
    ----------
    metric_values : ndarray, shape (n_subjects,) — per-subject metric values
    n_boot : int — bootstrap replicates
    ci : float — confidence level (default 0.95)
    random_state : int

    Returns
    -------
    (mean, lower, upper)
    """
    rng = np.random.default_rng(random_state)
    n = len(metric_values)
    boot_means = np.array(
        [rng.choice(metric_values, size=n, replace=True).mean() for _ in range(n_boot)]
    )
    alpha = 1.0 - ci
    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    mean  = float(metric_values.mean())
    return mean, lower, upper


# ---------------------------------------------------------------------------
# Statistical significance testing
# ---------------------------------------------------------------------------

def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d for paired differences."""
    diff = np.asarray(x) - np.asarray(y)
    return float(diff.mean() / (diff.std(ddof=1) + 1e-12))


def wilcoxon_holm(
    system_a_scores: List[np.ndarray],
    system_b_scores: List[np.ndarray],
    metric_names: List[str],
) -> List[Dict[str, Any]]:
    """
    Paired Wilcoxon signed-rank test with Holm-Bonferroni correction.

    Parameters
    ----------
    system_a_scores : list of per-subject metric vectors for system A
    system_b_scores : list of per-subject metric vectors for system B
    metric_names : list of str

    Returns
    -------
    list of dicts with keys: metric, p_raw, p_holm, cohens_d, significant
    """
    results = []
    raw_ps = []

    for a_vals, b_vals, name in zip(system_a_scores, system_b_scores, metric_names):
        a = np.asarray(a_vals)
        b = np.asarray(b_vals)
        try:
            _, p_raw = spstats.wilcoxon(a, b, alternative="two-sided")
        except Exception:
            p_raw = 1.0
        d = cohens_d(a, b)
        raw_ps.append(p_raw)
        results.append({"metric": name, "p_raw": p_raw, "cohens_d": d})

    # Holm-Bonferroni correction
    n = len(raw_ps)
    order = np.argsort(raw_ps)
    p_holm = [0.0] * n
    for rank, idx in enumerate(order):
        adjusted = raw_ps[idx] * (n - rank)
        p_holm[idx] = min(1.0, adjusted)

    for i, res in enumerate(results):
        res["p_holm"] = p_holm[i]
        res["significant"] = p_holm[i] < 0.05

    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def confusion_matrix_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
) -> str:
    """
    Return a formatted confusion matrix + classification report string.
    """
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=labels, zero_division=0
    )
    lines = ["Confusion Matrix:", str(cm), "", "Classification Report:", report]
    return "\n".join(lines)
