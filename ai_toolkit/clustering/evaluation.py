from ai_toolkit.neighbors.distances import euclidean_distance


def silhouette_score(X, labels):
    n = len(X)
    unique_labels = set(labels)
    if len(unique_labels) < 2:
        return 0.0
    scores = []
    for i in range(n):
        same = [euclidean_distance(X[i], X[j]) for j in range(n) if i != j and labels[j] == labels[i]]
        a = sum(same) / len(same) if same else 0.0
        b = min(
            sum(euclidean_distance(X[i], X[j]) for j in range(n) if labels[j] == lbl)
            / sum(1 for lbl_j in labels if lbl_j == lbl)
            for lbl in unique_labels
            if lbl != labels[i]
        )
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)
    return sum(scores) / len(scores)
