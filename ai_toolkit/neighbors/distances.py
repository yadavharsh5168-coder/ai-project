import math
from ai_toolkit.math_utils import dot, norm


def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def manhattan_distance(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


def cosine_distance(a, b):
    denom = norm(a) * norm(b)
    if denom < 1e-12:
        return 1.0
    return 1.0 - (dot(a, b) / denom)
