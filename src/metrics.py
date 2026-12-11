"""Evaluation metrics for cross-dataset device identification."""
from sklearn.metrics import f1_score, accuracy_score


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def per_class_f1(y_true, y_pred, classes):
    return dict(zip(classes, f1_score(y_true, y_pred, average=None,
                                      labels=range(len(classes)))))


def generalization_gap(cv_f1, dd_f1):
    """Headline metric: within-dataset F1 minus cross-dataset F1."""
    return cv_f1 - dd_f1
