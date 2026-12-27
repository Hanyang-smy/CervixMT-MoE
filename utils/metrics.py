import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, classification_report, roc_auc_score)


def _specificity_sensitivity(cm):
    sens, spec = [], []
    total = cm.sum()
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        sens.append(float(tp / (tp + fn)) if tp + fn else 0.0)
        spec.append(float(tn / (tn + fp)) if tn + fp else 0.0)
    return sens, spec


def compute_metrics(labels, probabilities, num_classes, class_names):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities.argmax(axis=1)
    class_ids = list(range(num_classes))
    cm = confusion_matrix(labels, predictions, labels=class_ids)
    sensitivity, specificity = _specificity_sensitivity(cm)
    try:
        auc_macro = float(roc_auc_score(labels, probabilities, labels=class_ids,
                                        multi_class="ovr", average="macro"))
    except ValueError:
        auc_macro = float("nan")
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, predictions, labels=class_ids, average="weighted", zero_division=0)),
        "auc_macro_ovr": auc_macro,
        "confusion_matrix": cm.tolist(),
        "sensitivity_per_class": sensitivity,
        "specificity_per_class": specificity,
        "classification_report": classification_report(labels, predictions, labels=class_ids,
            target_names=class_names, output_dict=True, zero_division=0),
    }
