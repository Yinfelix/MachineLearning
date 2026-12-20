"""比较文本表示和聚类参数。选择过程只使用正文和无监督指标。"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from features import OUT, SEED, K, project, split_data, vectorizer
from models import closest, density, hierarchy, internal, kmeans, mixture


def save(rows, name):
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{name}.csv", index=False)
    return table


def word_score(dist, labels):
    # 用同一份原始 TF-IDF 余弦距离比较不同维数，避免更换评价尺度。
    return silhouette_score(dist, labels, metric="precomputed")


def choose_space(train, val):
    vec = vectorizer()
    a = vec.fit_transform(train)
    b = vec.transform(val)
    dist = cosine_distances(b)
    rows = []
    best = -np.inf
    for dim in [10, 20, 30, 50, 100, 200, 300]:
        svd, x, z = project(a, b, dim)
        for unit in [False, True]:
            u, v = (normalize(x), normalize(z)) if unit else (x, z)
            ids = kmeans(u).predict(v)
            score = word_score(dist, ids)
            rows.append(dict(dim=dim, unit=unit, cosine=score,
                             variance=svd.explained_variance_ratio_.sum(), **internal(v, ids)))
            if unit and score > best:
                best = score
                chosen = dim, u, v
    result = save(rows, "dimensions")
    print(result[["dim", "unit", "cosine", "silhouette"]].round(5).to_string(index=False))
    return (*chosen, dist)


def stability(x, z, k, runs=15):
    base = kmeans(x, k).predict(z)
    rng = np.random.default_rng(SEED)
    rows = []
    for run in range(runs):
        draw = rng.choice(len(x), size=len(x), replace=True)
        pred = kmeans(x[draw], k).predict(z)
        rows.append(dict(k=k, run=run + 1, ARI=adjusted_rand_score(base, pred)))
    return rows


def scan_density(x, z):
    rows = []
    for minimum in [3, 5]:
        # 训练点自身计入 min_samples，半径来自相应近邻距离的分位数。
        radii = NearestNeighbors(n_neighbors=minimum).fit(x).kneighbors(x)[0][:, -1]
        np.savetxt(OUT / f"distances_{minimum}.txt", np.sort(radii), fmt="%.7f")
        for q in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.95]:
            eps = float(np.quantile(radii, q))
            _, ids = density(x, z, eps, minimum)
            record = internal(z, ids)
            # 除最大簇外，其余有效簇一共接收了多少篇文章？
            rows.append(dict(min_samples=minimum, q=q, eps=eps, **record,
                             other=record["assigned"]-record["largest"]))
    grid = save(rows, "density")
    return grid.sort_values(["other", "assigned"], ascending=False).iloc[0]


def main():
    OUT.mkdir(exist_ok=True)
    train, val, _ = split_data()
    dim, x, z, dist = choose_space(train.text_clean, val.text_clean)
    print("Selected dimension", dim, flush=True)
    sizes, runs = [], []
    for k in [4, 6, 8, 10, 12, 15, 20]:
        ids = kmeans(x, k).predict(z)
        sizes.append(dict(k=k, cosine=word_score(dist, ids), **internal(z, ids)))
        runs.extend(stability(x, z, k))
    save(sizes, "clusters")
    save(runs, "stability")

    links = []
    for link in ["ward", "average", "complete"]:
        _, centers = hierarchy(x, link)
        ids = closest(z, centers)
        links.append(dict(linkage=link, cosine=word_score(dist, ids), **internal(z, ids)))
    link = save(links, "linkages").sort_values("cosine").iloc[-1].linkage

    mixtures = []
    for cov in ["diag", "tied", "full"]:
        gm = mixture(x, cov)
        ids = gm.predict(z)
        mixtures.append(dict(cov=cov, BIC=gm.bic(x), cosine=word_score(dist, ids),
                             **internal(z, ids)))
    cov = save(mixtures, "mixtures").sort_values("BIC").iloc[0]["cov"]
    db = scan_density(x, z)
    params = dict(k=K, dim=int(dim), linkage=link, covariance=cov,
                  eps=float(db.eps), min_samples=int(db.min_samples))
    (OUT / "selection.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(params)


if __name__ == "__main__":
    main()
