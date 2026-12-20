"""仅用训练集做三折复查。每一折都重新学习词表和 SVD。"""
import json
import pandas as pd
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize

from features import K, SEED, OUT, project, split_data, vectorizer
from models import closest, kmeans, spherical


def cross_check(texts):
    folds = KFold(n_splits=3, shuffle=True, random_state=SEED)
    rows = []
    for fold, (fit, hold) in enumerate(folds.split(texts), 1):
        ref = vectorizer().fit(texts.iloc[fit])
        dist = cosine_distances(ref.transform(texts.iloc[hold]))
        for low, high in [(3, 0.5), (2, 0.5), (5, 0.5), (3, 0.3), (3, 0.7)]:
            vec = vectorizer(low, high)
            a = vec.fit_transform(texts.iloc[fit])
            b = vec.transform(texts.iloc[hold])
            for dim in ([10, 50, 200] if (low, high) == (3, 0.5) else [10]):
                _, x, z = project(a, b, dim)
                for unit in [False, True]:
                    u, v = (normalize(x), normalize(z)) if unit else (x, z)
                    labels = kmeans(u).predict(v)
                    score = silhouette_score(dist, labels, metric="precomputed")
                    rows.append([fold, low, high, dim, unit, score])
    columns = ["fold", "min_df", "max_df", "dim", "unit", "cosine"]
    pd.DataFrame(rows, columns=columns).to_csv(OUT / "folds.csv", index=False)


def same_start(train, val, dim):
    vec = vectorizer()
    a = vec.fit_transform(train)
    _, x, z = project(a, vec.transform(val), dim)
    x, z = normalize(x), normalize(z)
    rows = []
    for seed in range(SEED, SEED+10):
        start, _ = kmeans_plusplus(x, n_clusters=K, random_state=seed)
        model = KMeans(n_clusters=K, init=start, n_init=1, random_state=seed).fit(x)
        centers, path = spherical(x, start)
        for name, ids, steps in [("K-means", model.predict(z), model.n_iter_),
                                 ("Spherical", closest(z, centers), len(path))]:
            rows.append(dict(seed=seed, method=name, steps=steps,
                             silhouette=silhouette_score(z, ids)))
    pd.DataFrame(rows).to_csv(OUT / "same_start.csv", index=False)


if __name__ == "__main__":
    params = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    train, val, _ = split_data()
    cross_check(train.text_clean)
    same_start(train.text_clean, val.text_clean, params["dim"])
