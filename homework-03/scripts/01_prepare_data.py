"""
01_prepare_data.py
==================
清洗 20 Newsgroups / AG News，生成 train/val/test 划分。

关键原则
--------
1. 标签 (label_text) 只用于「分层抽样」和「最终评价」，绝不进入特征、绝不参与模型选择。
2. 所有清洗规则是「无监督」的：只看文本本身，不看标签。
3. 去重、去邮件头、去引用块，防止信息泄漏与指标虚高。

用法
----
    python scripts/01_prepare_data.py
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------- #
# 路径
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# 文本清洗
# --------------------------------------------------------------------------- #

# 邮件头字段（20NG 原始数据里可能残留，会直接泄漏新闻组名）
HEADER_RE = re.compile(
    r"^\s*(Newsgroups?|Path|Xref|From|Subject|Organization|Lines|Message-ID|"
    r"Reply-To|Distribution|NNTP-Posting-Host|Keywords|Summary|In-Reply-To|"
    r"References|Sender|Approved|Followup-To|Expires|X-[\w-]+)\s*:.*$",
    re.IGNORECASE | re.MULTILINE,
)

# 引用块（以 > 开头，常见于邮件回复，会引入别人的文本）
QUOTE_RE = re.compile(r"^\s*>.*$", re.MULTILINE)

# 签名分隔符之后的全部内容
SIG_RE = re.compile(r"^\s*--\s*$.*", re.DOTALL | re.MULTILINE)

# 邮箱地址
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")

# URL
URL_RE = re.compile(r"https?://\S+|www\.\S+")

# 纯分隔线 / 装饰性字符行
DECOR_RE = re.compile(r"^\s*[-=_*~#]{3,}\s*$", re.MULTILINE)

WS_RE = re.compile(r"[ \t\x0b\x0c\r]+")
MULTI_NL_RE = re.compile(r"\n{2,}")


def clean_text(text: str) -> str:
    """无监督清洗：去邮件头、引用、签名、邮箱、URL，归一化空白。"""
    if not isinstance(text, str):
        return ""
    t = text
    t = HEADER_RE.sub(" ", t)
    t = SIG_RE.sub(" ", t)
    t = QUOTE_RE.sub(" ", t)
    t = DECOR_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = t.replace("\x00", " ")
    t = WS_RE.sub(" ", t)
    t = MULTI_NL_RE.sub("\n", t)
    return t.strip()


def norm_for_dedup(text: str) -> str:
    """去重用的强归一化：小写、只留字母数字、压缩空白。"""
    t = text.lower()
    t = re.sub(r"[^a-z0-9一-鿿]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def text_hash(text: str) -> str:
    return hashlib.md5(norm_for_dedup(text).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# 数据集定义
# --------------------------------------------------------------------------- #

# 主线：8 类，刻意选成「4 对易混类别」
# 这样层次聚类应先分出 4 个超类再细分，K-means 容易在易混对上出错，
# 方法差异是「真差异」，报告有东西可写。
MAIN_CLASSES = [
    "comp.graphics",              # 与下一类易混（同为计算机图形/硬件）
    "comp.sys.ibm.pc.hardware",
    "rec.autos",                  # 与下一类易混（机动车）
    "rec.motorcycles",
    "rec.sport.baseball",         # 与下一类易混（体育）
    "rec.sport.hockey",
    "sci.med",                    # 相对好分（医学）
    "sci.space",                  # 相对好分（航天）
]

CLASS_GROUPS = {
    "计算机": ["comp.graphics", "comp.sys.ibm.pc.hardware"],
    "机动车": ["rec.autos", "rec.motorcycles"],
    "体育": ["rec.sport.baseball", "rec.sport.hockey"],
    "科学": ["sci.med", "sci.space"],
}


def load_20newsgroups() -> pd.DataFrame:
    tr = pd.read_json(RAW / "20newsgroups" / "train.jsonl", lines=True)
    te = pd.read_json(RAW / "20newsgroups" / "test.jsonl", lines=True)
    tr["orig_split"] = "train"
    te["orig_split"] = "test"
    df = pd.concat([tr, te], ignore_index=True)
    # 原数据有数字编码 label 和字符串 label_text；聚类任务只需要字符串类别名
    df = df.drop(columns=["label"]).rename(columns={"label_text": "label"})
    df = df[["text", "label", "orig_split"]].reset_index(drop=True)
    df["dataset"] = "20newsgroups"
    return df


def load_ag_news() -> pd.DataFrame:
    ag_names = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
    frames = []
    for split in ["train", "test"]:
        d = pd.read_parquet(RAW / "ag_news" / f"{split}.parquet")
        d = d.rename(columns={"label": "label_id"})
        d["label"] = d["label_id"].map(ag_names)
        d["orig_split"] = split
        frames.append(d[["text", "label", "orig_split"]])
    df = pd.concat(frames, ignore_index=True)
    df["dataset"] = "ag_news"
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def build(df: pd.DataFrame, name: str, min_chars: int = 50) -> pd.DataFrame:
    n0 = len(df)

    # 1) 清洗
    df = df.copy()
    df["text_clean"] = df["text"].map(clean_text)

    # 2) 丢弃过短 / 空文本（清洗后）
    too_short = df["text_clean"].str.len() < min_chars
    n_short = int(too_short.sum())
    df = df[~too_short].copy()

    # 3) 去重：按强归一化文本，保留首次出现
    df["_hash"] = df["text_clean"].map(text_hash)
    n_before = len(df)
    df = df.drop_duplicates(subset="_hash", keep="first").copy()
    n_dup = n_before - len(df)

    # 4) 丢弃清洗后为空的行
    df = df[df["text_clean"].str.strip().str.len() > 0].copy()
    df = df.drop(columns=["_hash"])

    # 5) 分层划分 train/val/test = 60/20/20
    #    注意：label 仅用于分层，保证各集合类别比例一致；不进入任何特征
    train_df, temp_df = train_test_split(
        df, test_size=0.4, random_state=RANDOM_STATE, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=RANDOM_STATE, stratify=temp_df["label"]
    )
    train_df = train_df.assign(split="train").reset_index(drop=True)
    val_df = val_df.assign(split="val").reset_index(drop=True)
    test_df = test_df.assign(split="test").reset_index(drop=True)

    out = pd.concat([train_df, val_df, test_df], ignore_index=True)
    out = out.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"\n[{name}]")
    print(f"  原始          : {n0:>6}")
    print(f"  过短(<{min_chars}) 丢弃 : {n_short:>6}")
    print(f"  重复丢弃      : {n_dup:>6}")
    print(f"  最终          : {len(out):>6}")
    print("  划分          :", out["split"].value_counts().to_dict())
    print("  类别数        :", out["label"].nunique())
    return out


def main() -> None:
    # ---------------- 20 Newsgroups ----------------
    ng = load_20newsgroups()
    ng_main = ng[ng["label"].isin(MAIN_CLASSES)].copy()
    ng_main = build(ng_main, "20NG-main (8 类)")
    ng_main.to_parquet(PROC / "20ng_main.parquet", index=False)

    ng_full = build(ng, "20NG-full (20 类)")
    ng_full.to_parquet(PROC / "20ng_full.parquet", index=False)

    # ---------------- AG News ----------------
    ag = load_ag_news()
    # AG News 是新闻正文，量较大；为控制实验时长抽样（无监督随机抽样，不看标签分布）
    ag = ag.sample(n=min(40000, len(ag)), random_state=RANDOM_STATE).reset_index(drop=True)
    ag = build(ag, "AG News (4 类, 抽样 4w)")
    ag.to_parquet(PROC / "ag_news.parquet", index=False)

    # ---------------- 数据说明 ----------------
    meta = {
        "random_state": RANDOM_STATE,
        "main_classes": MAIN_CLASSES,
        "class_groups": CLASS_GROUPS,
        "min_chars_after_clean": 50,
        "split_ratio": "train 60% / val 20% / test 20%",
        "label_usage": "标签仅用于分层抽样与最终评价；不进入特征、不参与模型选择",
        "files": {
            "20ng_main.parquet": "20 Newsgroups 8 类主线",
            "20ng_full.parquet": "20 Newsgroups 全部 20 类（规模/难度验证）",
            "ag_news.parquet": "AG News 4 类，4 万条抽样",
        },
    }
    (PROC / "dataset_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 60)
    print("处理完成，输出目录:", PROC)
    for f in sorted(PROC.glob("*.parquet")):
        d = pd.read_parquet(f)
        print(f"  {f.name:<22} {len(d):>6} 条  列: {list(d.columns)}")
        print(f"    split: {d['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
