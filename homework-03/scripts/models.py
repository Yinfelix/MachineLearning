"""训练时只用文本。层次聚类和 DBSCAN 的新样本分配规则写在这里。"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             calinski_harabasz_score, davies_bouldin_score, silhouette_score)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from features import K, SEED


def kmeans(x, k=K, seed=SEED):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)


def mixture(x, cov, k=K):
    return GaussianMixture(n_components=k, covariance_type=cov, n_init=3,
                           max_iter=200, random_state=SEED).fit(x)


def hierarchy(x, linkage):
    labels = AgglomerativeClustering(n_clusters=K, linkage=linkage).fit_predict(x)
    centers = np.vstack([x[labels == j].mean(axis=0) for j in range(K)])
    return labels, centers


def closest(x, centers):
    return euclidean_distances(x, centers).argmin(axis=1)


def density(x, other, eps, minimum):
    model = DBSCAN(eps=eps, min_samples=minimum).fit(x)
    cores = model.core_sample_indices_
    result = np.full(len(other), -1)
    if len(cores):
        distance, index = NearestNeighbors(n_neighbors=1).fit(x[cores]).kneighbors(other)
        near = distance[:, 0] <= eps
        result[near] = model.labels_[cores[index[near, 0]]]
    return model.labels_, result


def internal(x, labels):
    keep = labels != -1
    groups, counts = np.unique(labels[keep], return_counts=True)
    size = keep.sum()
    row = dict(n=len(labels), assigned=size, clusters=len(groups),
               noise=1-size/len(labels), largest=counts.max(initial=0))
    if 1 < len(groups) < size:
        data, ids = x[keep], labels[keep]
        row["silhouette"] = silhouette_score(data, ids, sample_size=min(3000, size),
                                             random_state=SEED)
        row["CH"] = calinski_harabasz_score(data, ids)
        row["DB"] = davies_bouldin_score(data, ids)
    return row


def external(truth, labels):
    return dict(ARI=adjusted_rand_score(truth, labels),
                NMI=normalized_mutual_info_score(truth, labels))


def spherical(x, start, steps=100):
    """球面 K-means。按方向分簇，每轮将各簇均值重新投到单位球面。"""
    centers = normalize(start)
    history = []
    for _ in range(steps):
        similarities = x @ centers.T
        labels = similarities.argmax(axis=1)
        history.append(float(similarities.max(axis=1).mean()))
        updated = centers.copy()
        for j in np.unique(labels):
            updated[j] = x[labels == j].mean(axis=0)
        updated = normalize(updated)
        if np.allclose(updated, centers):
            break
        centers = updated
    return centers, history
