"""用实验生成的表格绘制报告插图。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from features import OUT, split_data

FIG = OUT / "figures"
BLUE, TEAL, ORANGE = "#346499", "#00796e", "#c85a32"
COLORS = ["#2366ad", "#bc4c5c", "#dc8429", "#008779",
          "#7655a1", "#9c6237", "#429eba", "#74853b"]
CATEGORIES = ["计算机图形", "电脑硬件", "汽车", "摩托车", "棒球", "冰球", "医学", "航天"]
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 12, "axes.titlepad": 9, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
    "axes.edgecolor": "#637382", "axes.labelcolor": "#243849", "axes.axisbelow": True,
    "legend.frameon": False, "grid.color": "#e0e6eb", "grid.linewidth": 0.65,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def dataset():
    train, _, _ = split_data()
    counts = train.groupby("label").size()
    sizes = train.text_clean.str.len()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    bars = a.barh(CATEGORIES, counts, color=BLUE, height=0.68)
    a.bar_label(bars, padding=4, fontsize=10)
    a.set(xlim=(0, 675), xlabel="训练帖子数（篇）", title="（a）各新闻组的训练样本")
    a.invert_yaxis()
    a.grid(axis="x")
    b.hist(sizes, bins=np.geomspace(50, 60000, 28), color=TEAL, edgecolor="white")
    b.set_xscale("log")
    b.axvline(sizes.median(), ls="--", color=ORANGE, lw=1.8, label=f"中位数 {sizes.median():.0f}")
    b.set(xlabel="清洗后的字符数（对数刻度）", ylabel="训练帖子数（篇）",
          title="（b）正文长度分布")
    b.set_xticks([50, 200, 1000, 5000, 30000], ["50", "200", "1,000", "5,000", "30,000"])
    b.legend(loc="upper right")
    save(fig, "01_data")


def methods():
    t = pd.read_csv(OUT / "scores.csv").query("split == 'test'").iloc[:4]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 2.65), layout="constrained")
    for ax, key, color in zip(axes, ["ARI", "NMI"], [BLUE, TEAL]):
        bars = ax.barh(t.method, t[key], color=color, height=0.57)
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10.5)
        ax.set(xlim=(0, 0.64), xticks=np.arange(0, 0.61, 0.2), xlabel=key + "（越高越好）")
        ax.invert_yaxis()
        ax.grid(axis="x")
    save(fig, "02_methods")


def topics():
    pts = pd.read_csv(OUT / "map.csv")
    cards = pd.read_csv(OUT / "topics.csv")
    fig, ax = plt.subplots(figsize=(8.7, 4.6), layout="constrained")
    for j, group in pts.groupby("topic"):
        name = cards.loc[cards.topic == j, "name"].iloc[0]
        ax.scatter(group.x, group.y, color=COLORS[j-1], s=13, alpha=0.80, lw=0,
                   label=f"{j}  {name}  ({len(group)})")
        ax.text(group.x.median(), group.y.median(), str(j), ha="center", va="center",
                weight="bold", bbox=dict(boxstyle="circle,pad=0.22",fc="white",
                ec=COLORS[j-1], lw=1.3))
    ax.set(xlabel="t-SNE 第一维", ylabel="t-SNE 第二维")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=2.1,
              handletextpad=0.25, labelspacing=1.1, title="主题及测试篇数")
    save(fig, "03_map")

    values = pd.read_csv(OUT / "composition.csv", index_col=0).to_numpy()
    fig, ax = plt.subplots(figsize=(8.7, 4.65), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("freq", ["#f3f6f9", "#a2cfd5", "#105977"])
    ax.imshow(values, cmap=cmap, aspect="auto", vmin=0)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=11,
                color="white" if value >= 110 else "#1c344a")
    ax.set_yticks(range(8), CATEGORIES)
    ax.set_xticks(range(8), ["1 航天", "2 医学", "3 汽车", "4 体育",
                            "5 图形", "6 硬件", "7 求助", "8 骑行"])
    ax.set(xlabel="K-means 主题编号及简称", ylabel="原新闻组")
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, "04_composition")


def tuning():
    dims = pd.read_csv(OUT / "dimensions.csv")
    results = pd.read_csv(OUT / "ablation.csv").sort_values("dim")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.1, 3.5), layout="constrained")
    for unit, color, name in [(False, BLUE, "仅降维"), (True, TEAL, "降维后归一化")]:
        d = dims[dims.unit == unit]
        a.plot(d.dim.astype(str), d.cosine, color=color, marker="o" if unit else "s",
               ms=5, lw=1.8, label=name)
        r = results[results.unit == unit]
        bars = b.bar(np.arange(3) + (0.2 if unit else -0.2), r.ARI, 0.38, color=color)
        b.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    a.set(title="（a）验证集的原词空间轮廓系数", xlabel="SVD 维数", ylim=(0.002, 0.008))
    b.set(title="（b）独立测试集的 ARI", xlabel="SVD 维数", ylim=(0, 0.51))
    b.set_xticks(range(3), ["10", "50", "200"])
    for ax in (a, b):
        ax.grid(axis="y")
    a.legend(loc="lower center", ncol=2, columnspacing=1, handlelength=1.35, fontsize=9.5)
    save(fig, "05_tuning")


def density():
    d = pd.read_csv(OUT / "density.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.5), layout="constrained")
    for m, color in [(3, TEAL), (5, BLUE)]:
        r = np.loadtxt(OUT / f"distances_{m}.txt")
        a.plot(100*np.arange(1, len(r)+1)/len(r), r, color=color, lw=1.9,
               label=f"含自身第 {m} 近邻")
    a.set(xlabel="按距离升序排列的训练样本百分位", ylabel="欧氏距离", title="（a）训练集近邻距离")
    a.legend(loc="upper left")
    v = d[d.min_samples == 3]
    for values, label, color in [(v.n-v.assigned, "噪声", "#c7d0dc"), (v.largest, "最大簇", BLUE),
                                (v.other, "其余簇", TEAL)]:
        bottom = {"噪声": v.assigned, "最大簇": v.other, "其余簇": v.other*0}[label]
        b.bar(range(len(v)), values/v.n, bottom=bottom/v.n, color=color, label=label)
    b.set_xticks(range(len(v)), [f"{x:.3f}" for x in v.eps], rotation=45, fontsize=9.5)
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set(ylim=(0, 1.23), yticks=[0, .25, .50, .75, 1], xlabel="邻域半径",
          title="（b）验证集分配结果（最少 3 篇）")
    b.legend(ncol=3, loc="upper center", handlelength=1.1, columnspacing=1)
    save(fig, "06_density")


def stability():
    d = pd.read_csv(OUT / "stability.csv")
    h = pd.read_csv(OUT / "convergence.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for i, (k, group) in enumerate(d.groupby("k")):
        color = TEAL if k == 8 else BLUE
        a.scatter(i+np.linspace(-.15,.15,len(group)), group.ARI, color=color,
                  alpha=.5, s=16, lw=0)
        a.plot([i-.28, i+.28], [group.ARI.mean()]*2, color=color, lw=2.3)
    a.set_xticks(range(d.k.nunique()), sorted(d.k.unique()))
    a.set(title="（a）重抽样后的分组稳定性", xlabel="簇数 K", ylabel="与原分组的 ARI")
    b.plot(h.iteration, h.mean_cosine, marker="o", ms=3.1, color=TEAL)
    b.set(title="（b）球面 K-means 的迭代过程", xlabel="迭代次数", ylabel="平均余弦相似度")
    for ax in (a, b):
        ax.grid(axis="y")
    save(fig, "07_stability")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for draw in [dataset, methods, topics, tuning, density, stability]:
        draw()
