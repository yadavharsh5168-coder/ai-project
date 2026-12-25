from ai_toolkit.clustering import KMeans, silhouette_score
from ai_toolkit.datasets import make_blobs
from ai_toolkit.preprocessing import StandardScaler


def run_segmentation():
    X, _ = make_blobs(n_samples=45, centers=3, n_features=3, cluster_std=0.4, random_state=10)
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=3, random_state=10).fit(Xs)
    return silhouette_score(Xs, km.labels_)


if __name__ == "__main__":
    print(f"Silhouette: {run_segmentation():.3f}")
