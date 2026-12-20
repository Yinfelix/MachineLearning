"""按选定参数评估主实验，生成主题分布、归一化对照与二维地图。"""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import kmeans_plusplus
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

from features import OUT, K, SEED, project, split_data, vectorizer
from models import (closest, density, external, hierarchy, internal, kmeans,
                    mixture, spherical)


def compare_spherical(x, z):
    start, _ = kmeans_plusplus(x, n_clusters=K, random_state=SEED)
    centers, history = spherical(x, start)
    pd.DataFrame({"iteration": range(1, len(history)+1), "mean_cosine": history}).to_csv(
        OUT / "convergence.csv", index=False)
    return closest(x, centers), closest(z, centers)


def evaluate_main(params):
    train, val, test = split_data()
    vec = vectorizer()
    a = vec.fit_transform(train.text_clean)
    b = vec.transform(pd.concat([val.text_clean, test.text_clean]))
    _, x, z = project(a, b, params["dim"])
    x, z = normalize(x), normalize(z)
    km = kmeans(x)
    gm = mixture(x, params["covariance"])
    groups, centers = hierarchy(x, params["linkage"])
    pairs = {
        "K-means": (km.labels_, km.predict(z)),
        "Ward": (groups, closest(z, centers)),
        "GMM": (gm.predict(x), gm.predict(z)),
        "DBSCAN": density(x, z, params["eps"], params["min_samples"]),
        "Spherical": compare_spherical(x, z),
    }

    rows, predictions = [], []
    for frame, data, pos in [(train, x, 0), (val, z[:len(val)], 1), (test, z[len(val):], 2)]:
        part = frame.split.iloc[0]
        pred = frame[["split", "label"]].copy()
        for name, (fit, new) in pairs.items():
            ids = [fit, new[:len(val)], new[len(val):]][pos]
            # 文件里的主题从 1 开始，-1 专指噪声。
            pred[name] = np.where(ids < 0, -1, ids+1)
            scores = internal(data, ids)
            if part == "test":
                scores.update(external(frame.label, ids))
            rows.append(dict(split=part, method=name, **scores))
        predictions.append(pred)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False)
    pd.concat(predictions).sort_index().to_csv(OUT / "assignments.csv")
    print(scores[scores.split == "test"].round(4).to_string(index=False), flush=True)

    pred = predictions[-1]
    pd.crosstab(pred.label, pred["K-means"]).to_csv(OUT / "composition.csv")
    # 在 DBSCAN 能接收的同一批文章上再做一次对照。
    keep = pred.DBSCAN != -1
    data = z[len(val):][keep]
    common = []
    for name in pairs:
        ids = pred.loc[keep, name].to_numpy()
        common.append(dict(method=name, **internal(data, ids),
                           **external(pred.loc[keep, "label"], ids)))
    pd.DataFrame(common).to_csv(OUT / "common_subset.csv", index=False)

    tests = []
    for dim in [200, 50, params["dim"]]:
        _, u, v = project(a, b[len(val):], dim)
        for unit in [False, True]:
            left, right = (normalize(u), normalize(v)) if unit else (u, v)
            ids = kmeans(left).predict(right)
            tests.append(dict(dim=dim, unit=unit, **internal(right, ids),
                              **external(test.label, ids)))
    pd.DataFrame(tests).to_csv(OUT / "ablation.csv", index=False)
    coords = TSNE(n_components=2, perplexity=35, init="pca", learning_rate="auto",
                  random_state=SEED).fit_transform(z[len(val):])
    plane = pd.DataFrame(coords, index=test.index, columns=["x", "y"])
    plane["topic"] = pred["K-means"]
    plane.to_csv(OUT / "map.csv")
    return len(vec.vocabulary_)


def main():
    params = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    print("Frozen parameters:", params, flush=True)
    vocab = evaluate_main(params)
    print("Training vocabulary:", vocab, flush=True)


if __name__ == "__main__":
    main()
