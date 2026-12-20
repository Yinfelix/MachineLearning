"""核对样本划分、原始逐篇分配、外部评价和归档结果之间的一致性。"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from features import OUT, split_data

parts = split_data()
data = pd.concat(parts).sort_index()
pred = pd.read_csv(OUT / "assignments.csv", index_col="doc_id")
pd.testing.assert_frame_equal(data[["split", "label"]], pred[["split", "label"]])
for name in ["20ng_main", "20ng_full", "ag_news"]:
    articles = pd.concat(split_data(name))
    keys = articles.text_clean.str.lower().str.replace(r"[^a-z0-9一-鿿]+", " ", regex=True)
    assert keys.str.strip().is_unique and articles.text_clean.str.len().min() >= 50

test = pred[pred.split == "test"]
scores = pd.read_csv(OUT / "scores.csv").query("split == 'test'")
for row in scores.itertuples():
    ids = test[row.method]
    assert row.assigned == (ids != -1).sum()
    assert row.clusters == ids[ids != -1].nunique()
    assert np.isclose(row.ARI, adjusted_rand_score(test.label, ids))
    assert np.isclose(row.NMI, normalized_mutual_info_score(test.label, ids))

matrix = pd.read_csv(OUT / "composition.csv", index_col=0)
np.testing.assert_array_equal(matrix, pd.crosstab(test.label, test["K-means"]))
points = pd.read_csv(OUT / "map.csv", index_col="doc_id")
assert points.topic.sort_index().equals(test["K-means"])
example = json.loads((OUT / "demo.json").read_text(encoding="utf-8"))
neighbors = pred.loc[[item["doc_id"] for item in example["matches"]]]
assert len(neighbors) == 5 and (neighbors.split == "train").all()
assert (neighbors["K-means"] == example["topic"]).all()
assert (np.diff(pd.read_csv(OUT / "convergence.csv").mean_cosine) >= -1e-6).all()
print("通过数据划分、逐篇预测、ARI/NMI、主题地图、归档检索和球面迭代检查。")
