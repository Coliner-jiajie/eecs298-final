import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, recall_score


def summarize(y_true, y_pred, loss):
    return {"loss": float(loss),
            "acc": float((y_true == y_pred).mean()),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "per_class_recall": recall_score(y_true, y_pred, average=None, labels=list(range(10))).tolist(),
            "confusion": confusion_matrix(y_true, y_pred, labels=list(range(10))).tolist()}
