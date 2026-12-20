"""保留主实验选定的表示参数，分别在两份语料的训练集上重建词表与模型。"""
import json

import pandas as pd
from sklearn.preprocessing import normalize

from features import OUT, project, split_data, vectorizer
from models import external, internal, kmeans, mixture


def transfer(name, k, params):
    train, _, test = split_data(name)
    vec = vectorizer()
    a = vec.fit_transform(train.text_clean)
    _, x, z = project(a, vec.transform(test.text_clean), params["dim"])
    x, z = normalize(x), normalize(z)
    models = {"K-means": kmeans(x, k), "GMM": mixture(x, params["covariance"], k)}
    rows = []
    for method, model in models.items():
        ids = model.predict(z)
        rows.append(dict(dataset=name, method=method, vocab=a.shape[1], k=k,
                         **internal(z, ids), **external(test.label, ids)))
    return rows


if __name__ == "__main__":
    params = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    results = transfer("ag_news", 4, params) + transfer("20ng_full", 20, params)
    pd.DataFrame(results).to_csv(OUT / "transfer.csv", index=False)
    print(pd.DataFrame(results).round(4).to_string(index=False))
