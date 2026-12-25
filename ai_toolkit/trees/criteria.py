import math
from collections import Counter


def gini_impurity(y):
    if not y:
        return 0.0
    n = len(y)
    counts = Counter(y)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def entropy(y):
    if not y:
        return 0.0
    n = len(y)
    counts = Counter(y)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)
