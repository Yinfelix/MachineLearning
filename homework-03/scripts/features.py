"""
02_features.py
==============
文本特征构建：TF-IDF -> (可选) L2 归一化 -> TruncatedSVD。

防泄漏设计
----------
所有 vectorizer / SVD / 归一化只在 train 上 fit，val/test 只 transform。
这是作业明确要求、也是最容易扣分的地方。

用法
----
    from features import build_features
    Xtr, Xva, Xte, art = build_features(train_df, val_df, test_df)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


@dataclass
class FeatureArtifacts:
    """保存所有需要复用的拟合产物，便于测试集 / 新文档 transform。"""

    vectorizer: TfidfVectorizer
    svd: TruncatedSVD | None = None
    l2_normalize_tfidf: bool = True
    n_features: int = 0
    n_components: int | None = None
    explained_variance_ratio: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


def build_features(
    train_texts,
    val_texts,
    test_texts,
    *,
    n_components: int = 200,
    min_df: int = 3,
    max_df: float = 0.5,
    ngram_range: tuple[int, int] = (1, 2),
    sublinear_tf: bool = True,
    l2_normalize_tfidf: bool = True,
    use_svd: bool = True,
    random_state: int = 42,
) -> tuple[Any, Any, Any, FeatureArtifacts]:
    """
    返回 (Xtr, Xva, Xte, artifacts)。

    use_svd=False 时返回稀疏 TF-IDF（供需要稀疏输入的方法，如部分层次聚类实现）；
    use_svd=True  时返回稠密 SVD 表示（K-means / GMM / 指标计算用，速度快且更稳）。
    """
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        strip_accents="unicode",
        dtype=np.float32,
    )
    # 只在训练集上 fit —— 防泄漏关键
    Xtr = vec.fit_transform(train_texts)
    Xva = vec.transform(val_texts)
    Xte = vec.transform(test_texts)

    if l2_normalize_tfidf:
        Xtr = normalize(Xtr)
        Xva = normalize(Xva)
        Xte = normalize(Xte)

    art = FeatureArtifacts(
        vectorizer=vec,
        l2_normalize_tfidf=l2_normalize_tfidf,
        n_features=Xtr.shape[1],
        params=dict(
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            use_svd=use_svd,
            n_components=n_components if use_svd else None,
        ),
    )

    if not use_svd:
        return Xtr, Xva, Xte, art

    # SVD 也只在训练集上 fit
    n_comp = min(n_components, min(Xtr.shape) - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=random_state, algorithm="randomized")
    Ztr = svd.fit_transform(Xtr).astype(np.float32)
    Zva = svd.transform(Xva).astype(np.float32)
    Zte = svd.transform(Xte).astype(np.float32)

    art.svd = svd
    art.n_components = n_comp
    art.explained_variance_ratio = float(svd.explained_variance_ratio_.sum())

    return Ztr, Zva, Zte, art


def transform_new(texts, art: FeatureArtifacts) -> np.ndarray:
    """把新文档映射到同一特征空间（用于「新文章归档」功能）。"""
    X = art.vectorizer.transform(texts)
    if art.l2_normalize_tfidf:
        X = normalize(X)
    if art.svd is not None:
        return art.svd.transform(X).astype(np.float32)
    return X
