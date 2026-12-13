"""
03_baseline_check.py
====================
快速验证：特征流程能否跑通，各方法的 baseline 表现如何。
仅用于「确认管线可行 + 给计划文档提供真实数字」，正式实验见后续脚本。

用法
----
    python scripts/03_baseline_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from features import build_features  # noqa: E402

RANDOM_STATE = 42


def evaluate(X, labels, y_true, name, noise_label=-1):
    """统一评价：内部指标在全部点上算；含噪声时额外报告排除噪声后的结果。"""
    labels = np.asarray(labels)
    y_true = np.asarray(y_true)
    n = len(labels)
    n_clusters = len(set(labels)) - (1 if noise_label in labels else 0)
    noise_mask = labels == noise_label
    noise_ratio = noise_mask.mean()

    res = {
        "method": name,
        "n_clusters": n_clusters,
        "noise_ratio": round(float(noise_ratio), 4),
    }

    # 外部指标（仅评价用）
    res["ARI"] = round(float(adjusted_rand_score(y_true, labels)), 4)
    res["NMI"] = round(float(normalized_mutual_info_score(y_true, labels)), 4)

    # 内部指标：需要 >=2 个簇且样本足够
    keep = ~noise_mask
    Xk, lk = X[keep], labels[keep]
    if len(set(lk)) >= 2 and len(lk) > len(set(lk)):
        # 子采样加速轮廓系数（大样本 O(n^2)）
        sample = min(3000, len(lk))
        res["silhouette"] = round(
            float(silhouette_score(Xk, lk, sample_size=sample, random_state=RANDOM_STATE)), 4
        )
        res["CH"] = round(float(calinski_harabasz_score(Xk, lk)), 2)
        res["DB"] = round(float(davies_bouldin_score(Xk, lk)), 4)
    else:
        res["silhouette"] = res["CH"] = res["DB"] = None

    res["n_evaluated"] = int(keep.sum())
    return res


def main() -> None:
    d = pd.read_parquet(ROOT / "data" / "processed" / "20ng_main.parquet")
    tr = d[d["split"] == "train"]
    va = d[d["split"] == "val"]
    te = d[d["split"] == "test"]
    print(f"train={len(tr)} val={len(va)} test={len(te)}")

    t0 = time.time()
    Ztr, Zva, Zte, art = build_features(
        tr["text_clean"], va["text_clean"], te["text_clean"],
        n_components=200, min_df=3, max_df=0.5, ngram_range=(1, 2),
    )
    print(f"特征: TF-IDF {art.n_features} 维 -> SVD {art.n_components} 维 "
          f"(解释方差 {art.explained_variance_ratio:.3f}), 用时 {time.time()-t0:.1f}s")

    K = tr["label"].nunique()
    y_va = va["label"].values
    results = []

    # ---- K-means ----
    t = time.time()
    km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
    km.fit(Ztr)
    lab = km.predict(Zva)
    r = evaluate(Zva, lab, y_va, "KMeans (k=8)")
    r["time_s"] = round(time.time() - t, 1)
    results.append(r)
    print(f"  KMeans 完成 {r['time_s']}s  ARI={r['ARI']} NMI={r['NMI']}")

    # ---- GMM ----
    t = time.time()
    gm = GaussianMixture(n_components=K, covariance_type="diag",
                         random_state=RANDOM_STATE, max_iter=200)
    gm.fit(Ztr)
    lab = gm.predict(Zva)
    r = evaluate(Zva, lab, y_va, "GMM (k=8, diag)")
    r["time_s"] = round(time.time() - t, 1)
    results.append(r)
    print(f"  GMM 完成 {r['time_s']}s  ARI={r['ARI']} NMI={r['NMI']}")

    # ---- 层次聚类（ward，在训练集上） ----
    t = time.time()
    hc = AgglomerativeClustering(n_clusters=K, linkage="ward")
    lab_tr = hc.fit_predict(Ztr)
    # 层次聚类无 predict：用「最近质心」把 val 归入训练簇（报告里需说明）
    cent = np.vstack([Ztr[lab_tr == c].mean(0) for c in range(K)])
    lab = np.argmin(((Zva[:, None, :] - cent[None, :, :]) ** 2).sum(-1), axis=1)
    r = evaluate(Zva, lab, y_va, "Agglomerative (ward)")
    r["time_s"] = round(time.time() - t, 1)
    results.append(r)
    print(f"  Agglomerative 完成 {r['time_s']}s  ARI={r['ARI']} NMI={r['NMI']}")

    # ---- DBSCAN（密度，直接在 SVD 空间） ----
    t = time.time()
    db = DBSCAN(eps=0.6, min_samples=5, metric="euclidean", n_jobs=-1)
    lab = db.fit_predict(Zva)
    r = evaluate(Zva, lab, y_va, "DBSCAN (eps=0.6)")
    r["time_s"] = round(time.time() - t, 1)
    results.append(r)
    print(f"  DBSCAN 完成 {r['time_s']}s  clusters={r['n_clusters']} "
          f"noise={r['noise_ratio']:.1%}  ARI={r['ARI']}")

    out = pd.DataFrame(results)
    print("\n" + "=" * 100)
    print(out.to_string(index=False))
    (ROOT / "docs").mkdir(exist_ok=True)
    out.to_csv(ROOT / "docs" / "baseline_results.csv", index=False)
    print(f"\n已保存 -> docs/baseline_results.csv")


if __name__ == "__main__":
    main()
