def accuracy_score(y_true, y_pred):
    if not y_true:
        return 0.0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)


def precision_score(y_true, y_pred, pos_label=1):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == pos_label and b == pos_label)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a != pos_label and b == pos_label)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall_score(y_true, y_pred, pos_label=1):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == pos_label and b == pos_label)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == pos_label and b != pos_label)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true, y_pred, pos_label=1):
    p = precision_score(y_true, y_pred, pos_label=pos_label)
    r = recall_score(y_true, y_pred, pos_label=pos_label)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
