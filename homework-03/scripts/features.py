"""训练集拟合文本表示，验证集和新文章复用相同的词表与投影。"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
SEED = 42
K = 8

HEADER = re.compile(
    r"^\s*(Newsgroups?|Path|Xref|From|Subject|Organization|Lines|Message-ID|"
    r"Reply-To|Distribution|NNTP-Posting-Host|Keywords|Summary|In-Reply-To|"
    r"References|Sender|Approved|Followup-To|Expires|X-[\w-]+)\s*:.*$", re.I | re.M
)


def clean_text(text):
    text = HEADER.sub(" ", text)
    text = re.sub(r"^\s*--\s*$.*", " ", text, flags=re.S | re.M)
    text = re.sub(r"^\s*>.*$", " ", text, flags=re.M)
    text = re.sub(r"^\s*[-=_*~#]{3,}\s*$", " ", text, flags=re.M)
    text = re.sub(r"\S+@\S+\.\S+|https?://\S+|www\.\S+|\x00", " ", text)
    text = re.sub(r"[ \t\x0b\x0c\r]+", " ", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def split_data(name="20ng_main"):
    df = pd.read_parquet(DATA / "processed" / f"{name}.parquet",
                         columns=["text_clean", "label", "split"])
    df.index.name = "doc_id"
    return [df[df.split == part] for part in ("train", "val", "test")]


def vectorizer(min_df=3, max_df=0.5):
    return TfidfVectorizer(stop_words="english", strip_accents="unicode",
                           ngram_range=(1, 2), min_df=min_df, max_df=max_df,
                           dtype=np.float32, sublinear_tf=True)


def projection(dim):
    return TruncatedSVD(n_components=dim, random_state=SEED)


def project(train, other, dim):
    svd = projection(dim)
    x = svd.fit_transform(train)
    return svd, x, svd.transform(other)
