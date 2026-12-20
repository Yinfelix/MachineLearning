# 实验三　基于无监督聚类的新闻主题发现与自动归档

只用英文正文给帖子分组。对一篇新帖，程序给出主题名称、代表词和同主题的 5 篇相似训练帖。

[阅读 PDF 报告](report/实验3报告_新闻主题聚类.pdf) · [编辑 Word 报告](report/实验3报告_新闻主题聚类.docx) · [浏览主题词](outputs/topics.csv) · [查看检索示例](outputs/demo.json)

![测试集 1,484 篇帖子的主题地图](outputs/figures/03_map.png)

## 运行

在本文件所在目录打开终端。实验使用 Windows、Python 3.11.5 和 CPU，依赖版本见 [requirements.txt](requirements.txt)。推荐使用独立的 Python 3.11 环境。安装依赖后，所有计算都在本地进行。

```bash
python -m pip install -r requirements.txt
```

**直接体验归档**。运行第一条命令查看报告中的航天示例，也可以像第二条命令一样传入自己的英文文本。

```bash
python scripts/archive.py
python scripts/archive.py "The team won the hockey game and reached the playoffs after a strong season on the ice."
```

第一条返回“航天探索”，第二条返回“体育赛事”。每次运行都用已有的训练集重新拟合词表、降维模型与 K-means。输出的 `doc_id` 是清洗后数据表从 0 开始的行号，`cosine` 是新帖与候选帖的 TF-IDF 余弦相似度。

**从原始数据完整复现**。下列命令依次执行数据准备、参数选择、三折验证、主实验、扩展实验、主题归档、绘图和结果校验。运行时会更新 `data/processed/` 和 `outputs/` 里的生成文件。

```bash
python scripts/run_all.py
```

单独重建数据可运行 `python scripts/01_prepare_data.py`。完整复现后可随时用 `python scripts/verify.py` 复查划分、逐篇预测、ARI、NMI、主题地图、相似帖和迭代记录。绘图使用微软雅黑、苹方或 Noto Sans CJK SC，确保系统中装有其中一种中文字体。

## 数据和划分

原始文件已随项目提供。两份语料都先合并原有的训练集和测试集，清洗、去重后按类别分层抽样，随机种子为 42。AG News 在清洗前随机抽取 40,000 篇。

| 来源 | 原始文件 | 用途 | 训练集 | 验证集 | 测试集 |
| --- | --- | --- | ---: | ---: | ---: |
| [20 Newsgroups](https://huggingface.co/datasets/SetFit/20_newsgroups) | `data/raw/20newsgroups/*.jsonl` | 八个新闻组 | 4,450 | 1,483 | 1,484 |
| 20 Newsgroups | 同上 | 全部新闻组 | 10,632 | 3,544 | 3,544 |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | `data/raw/ag_news/*.parquet` | 四类新闻 | 23,978 | 7,993 | 7,993 |

训练数据决定 TF-IDF 词表、逆文档频率和截断 SVD 的投影方向。主实验将 23,802 维的文档向量压缩至 10 维，再做 L2 归一化。原始类别用于选取新闻组、分层划分和分组后的对照分析。三折验证时，每一折都重新拟合特征变换。

## 测试结果

| 方法 | 已归档篇数 | 簇数 | 轮廓系数 | ARI | NMI |
| --- | ---: | ---: | ---: | ---: | ---: |
| K-means | 1,484 | 8 | 0.2354 | 0.4104 | 0.4974 |
| Ward 层次聚类 | 1,484 | 8 | 0.2296 | 0.4219 | 0.4869 |
| 高斯混合模型 | 1,484 | 8 | 0.1806 | 0.3429 | 0.4380 |
| DBSCAN | 719 | 37 | −0.1377 | 0.0963 | 0.2920 |
| 手写球面 K-means | 1,484 | 8 | 0.2434 | 0.4004 | 0.4882 |

DBSCAN 的内部指标按 719 篇已归档帖子计算。ARI 和 NMI 使用全部测试帖，将其余 765 篇噪声记为一组。[相同 719 篇帖子的对照结果](outputs/common_subset.csv)可用于比较各方法的分组质量。

主实验在验证集上按原始 TF-IDF 余弦轮廓系数选择维数。上表的轮廓系数在归一化后的 10 维空间中按欧氏距离计算。保持 10 维和 8 簇不变，降维后增加归一化使 K-means 的测试集 ARI 从 0.1922 提高到 0.4104。全部归档主题中，“体育赛事”收录 322 篇测试帖，其中 310 篇来自棒球和冰球新闻组。

## 代码和输出

| 脚本 | 任务 | 主要文件 |
| --- | --- | --- |
| `01_prepare_data.py`、`features.py` | 清洗文本、去重、分层划分、构建文档向量 | [清洗记录](outputs/cleaning.csv) |
| `models.py`、`03_baseline_check.py` | 实现聚类与新样本分配，选择维数、连接方法、协方差和密度参数 | [最终参数](outputs/selection.json)、[参数比较](outputs/dimensions.csv) |
| `robustness.py` | 三折复查，同一组起点比较两种 K-means | [三折结果](outputs/folds.csv)、[初始化对照](outputs/same_start.csv) |
| `04_experiments.py` | 逐篇归档、计算指标、比较归一化效果 | [分配记录](outputs/assignments.csv)、[指标](outputs/scores.csv)、[归一化对照](outputs/ablation.csv) |
| `05_transfer.py` | 在全部新闻组和 AG News 上分别重训 | [扩展实验](outputs/transfer.csv) |
| `archive.py` | 每簇提取 10 个词和 3 篇代表帖，检索新帖 | [主题](outputs/topics.csv)、[代表帖](outputs/representatives.csv) |
| `plots.py`、`verify.py` | 生成报告插图，检查结果一致性 | [七张插图](outputs/figures/) |

[主题名称表](docs/names.csv)记录了代表训练帖与人工命名的对应关系。聚类后按代表帖所在的簇匹配名称，便于追溯主题来源。

## 小组分工

| 成员 | 分工 |
| --- | --- |
| 尹誉（2451313） | 整理语料、清洗文本、提取特征、三折验证 |
| 佟宇璇（2451311） | K-means 和层次聚类、簇数与抽样稳定性 |
| 张孙霖（2453854） | 高斯混合模型、密度聚类、参数与噪声分析 |
| 蓝浩（2452057） | 球面聚类、新帖归档、主题地图与各簇分析 |

## 方法参考

[scikit-learn 文本聚类示例](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html) · [聚类方法](https://scikit-learn.org/stable/modules/clustering.html) · [高斯混合模型](https://scikit-learn.org/stable/modules/mixture.html)
