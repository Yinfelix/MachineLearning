"""用训练语料生成主题卡片，并为一段新文本检索同簇的五篇相似帖子。"""
import argparse
import json
import os

# 单独演示时与整套实验采用相同的线程数。
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from features import OUT, ROOT, clean_text, projection, split_data, vectorizer
from models import kmeans

EXAMPLE = ("NASA engineers checked the shuttle engines before launch. "
           "The space shuttle will carry a satellite into orbit.")


def fit_archive():
    train, _, _ = split_data()
    params = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    vec = vectorizer()
    words = vec.fit_transform(train.text_clean)
    svd = projection(params["dim"])
    x = normalize(svd.fit_transform(words))
    model = kmeans(x, params["k"])
    return train, vec, words, svd, x, model


def excerpt(text):
    return " ".join(text.split())[:160].rstrip()


def describe(archive):
    train, vec, words, _, x, model = archive
    vocab = vec.get_feature_names_out()
    avg = np.asarray(words.mean(axis=0)).ravel()
    cards, examples = [], []
    for j, center in enumerate(model.cluster_centers_):
        inside = np.flatnonzero(model.labels_ == j)
        diff = np.asarray(words[inside].mean(axis=0)).ravel() - avg
        ranked = diff.argsort()[::-1]
        terms = [vocab[i] for i in ranked if vocab[i].isalpha() and len(vocab[i]) >= 3][:10]
        cards.append(dict(topic=j+1, train=len(inside), keywords=", ".join(terms)))
        distance = np.linalg.norm(x[inside]-center, axis=1)
        for i in inside[distance.argsort()[:3]]:
            examples.append(dict(topic=j+1, doc_id=train.index[i],
                                 excerpt=excerpt(train.text_clean.iloc[i])))
    cards = pd.DataFrame(cards)
    # 名称来自对训练语料的人工阅读，重新运行时用代表文章定位簇，避免编号置换。
    names = pd.read_csv(ROOT / "docs" / "names.csv")
    membership = pd.Series(model.labels_ + 1, index=train.index)
    names["topic"] = names.doc_id.map(membership)
    titles = names.groupby("topic").name.agg("、".join)
    cards["name"] = cards.topic.map(titles).fillna("其他讨论")
    return cards, pd.DataFrame(examples)


def predict_topic(text, archive, cards):
    train, vec, words, svd, _, model = archive
    cleaned = [clean_text(text)]
    query = vec.transform(cleaned)
    if query.nnz == 0:
        return {"message": "正文没有匹配到训练词表中的词，请补充英文内容。"}
    j = model.predict(normalize(svd.transform(query)))[0]
    inside = np.flatnonzero(model.labels_ == j)
    score = (words[inside] @ query.T).toarray().ravel()
    matches = []
    for pos in score.argsort()[::-1][:5]:
        i = inside[pos]
        matches.append(dict(doc_id=int(train.index[i]), cosine=round(float(score[pos]), 4),
                            excerpt=excerpt(train.text_clean.iloc[i])))
    card = cards.loc[cards.topic == j+1].iloc[0]
    return dict(topic=int(j+1), name=card["name"], keywords=card.keywords, matches=matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default=EXAMPLE)
    args = parser.parse_args()
    archive = fit_archive()
    cards, examples = describe(archive)
    result = predict_topic(args.text, archive, cards)
    if args.text == EXAMPLE:
        cards.to_csv(OUT / "topics.csv", index=False)
        examples.to_csv(OUT / "representatives.csv", index=False)
        (OUT / "demo.json").write_text(json.dumps({"input": EXAMPLE, **result},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
