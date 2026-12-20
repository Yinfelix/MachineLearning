"""从原始文件重建三份语料。每篇文章在清洗、去重后再分配到一个子集。"""
import pandas as pd
from sklearn.model_selection import train_test_split

from features import DATA, OUT, SEED, clean_text

RAW = DATA / "raw"
CLASSES = ["comp.graphics", "comp.sys.ibm.pc.hardware", "rec.autos", "rec.motorcycles",
           "rec.sport.baseball", "rec.sport.hockey", "sci.med", "sci.space"]


def prepare(df, name):
    start = len(df)
    df = df.copy()
    df["text_clean"] = df.text.fillna("").map(clean_text)
    df = df[df.text_clean.str.len() >= 50]
    short = start - len(df)
    key = df.text_clean.str.lower().str.replace(r"[^a-z0-9一-鿿]+", " ", regex=True).str.strip()
    df = df[~key.duplicated()]

    train, rest = train_test_split(df, test_size=0.4, stratify=df.label, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
    parts = [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    data = pd.concat(parts).sample(frac=1, random_state=SEED, ignore_index=True)
    data.to_parquet(DATA / "processed" / f"{name}.parquet", index=False)
    return dict(dataset=name, original=start, short=short, duplicates=start-short-len(data),
                total=len(data), train=len(train), val=len(val), test=len(test))


def main():
    OUT.mkdir(exist_ok=True)
    (DATA / "processed").mkdir(exist_ok=True)
    ng, ag = [], []
    for part in ("train", "test"):
        posts = pd.read_json(RAW / "20newsgroups" / f"{part}.jsonl", lines=True)
        posts = posts[["text", "label_text"]].rename(columns={"label_text": "label"})
        ng.append(posts.assign(orig_split=part, dataset="20newsgroups"))
        news = pd.read_parquet(RAW / "ag_news" / f"{part}.parquet")
        news["label"] = news.label.map(dict(enumerate(["World", "Sports", "Business", "Sci/Tech"])))
        ag.append(news[["text", "label"]].assign(orig_split=part, dataset="ag_news"))

    ng = pd.concat(ng, ignore_index=True)
    ag = pd.concat(ag, ignore_index=True).sample(40000, random_state=SEED)
    rows = [prepare(ng[ng.label.isin(CLASSES)], "20ng_main"),
            prepare(ng, "20ng_full"), prepare(ag, "ag_news")]
    counts = pd.DataFrame(rows)
    counts.to_csv(OUT / "cleaning.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
