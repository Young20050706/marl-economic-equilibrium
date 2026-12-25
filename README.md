# 多智能体强化学习能否学出经济均衡？

**从双厂商定价到供应链金融** · 多智能体强化学习课程研究 · 中文在线附录与复现资料

[在线附录 PDF（10 页）](appendix/Online_Appendix.pdf) · [下载 v1.0.1 复现包](https://github.com/Young20050706/marl-economic-equilibrium/archive/refs/tags/v1.0.1.zip) · [数据与统计口径](data/README.md) · [从头训练](training/README.md)

各自追求收益的算法能否维持高价、分担赊账业务，或者共同维持一条供应链？本项目从有理论基准的双厂商市场出发，分别检查市场结果、策略稳定性和企业单方改变策略的获利空间。所有数据均来自模拟。

## 三个可以独立核对的问题

| 在线附录 | 复核问题 | 数据入口 |
|---|---|---|
| A1–A3 · 第 2–4 页 | 最后一期报价相同，更早的价格历史还重要吗？ | [开局回放](data/A/opening_paths.csv) · [固定与重选参数](data/A/memory.csv) |
| B1–B3 · 第 5–7 页 | 两种分工都可行时，哪家企业更愿意赊账？ | [理论网格](data/B/funding_grid.csv) · [逐种子选择](data/B/funding.csv) |
| C1–C3 · 第 8–10 页 | 一家企业有利可图的选择，所有企业一起做还划算吗？ | [逐厂现金流](data/C/coordination.csv) · [退出冲击](data/C/exit.csv) |

## 在普通电脑上核验

下载复现包并解压，或克隆仓库。在根目录执行以下命令。核数只用 Python 标准库，建议 Python 3.10 或更高版本。无需 GPU、训练权重或原始项目目录。

```bash
python replication/verify.py
```

脚本先核对 [文件摘要](SHA256SUMS)，再读取 CSV、重算均值和配对差、检查分母，并将结果与实验汇总对照。最后显示 `All numeric checks passed.`。加上 `--json estimates.json` 可保存主要估计。复核使用已冻结策略的评估记录，完整训练的范围和硬件要求另见[训练说明](training/README.md)。

重画七张附录图需要 NumPy、Matplotlib 和系统中文字体。发布版图表使用楷体 GB2312 和 Arial。绘图脚本会查找已安装的替代字体，也可以用环境变量 `MARL_CJK_FONT` 指定本机中文字体文件。字体或库版本变化可能改变字形与排版。脚本默认写入 `generated/`，保留发布时的原图。

```bash
python -m pip install -r requirements.txt
python replication/figures.py
```

## A · 早期报价与长期价格

在纯定价市场中，保持最后一期双方报价均为 1.75 元，后续随机数相同，只改变更早七期的历史。八期记忆 MAPPO 在低、高两种开局下的长期均价为 **1.4854 和 1.9999 元**。一期模型两组均为 1.5361 元。该对照说明这组策略有持续的历史依赖，单凭高报价无法判断是否形成合谋均衡。

![图 A3，左右分别为指定开局的配对报价和随机开局的长期均价分布](figures/A3.png)

## B · 资金成本与商业信用

在两种纯策略分工都可成立的 30 个非对称市场中，REINFORCE 和 MAPPO 各有 120/120 条筛选记录显示，资金成本较低的一家开通概率更高。按概率和报价同时判断，匹配纯策略均衡的记录分别为 **112/120 和 120/120**。每个市场使用相同的四个种子，240 条训练记录包含镜像市场。

![图 B3，左为理论纯策略分布，右为两种分工均可行区域的低成本店单独开通概率](figures/B3.png)

## C · 个体激励和供应链协调

在每类三家企业的市场里，一家成品厂把零件采购报价每件降低 0.25 元，平均折现扣息经营现金流增加 **13.32 元**。12 家企业同时采用各自的调整规则时，成品厂平均减少 **35.49 元**。两者均以全部企业保持原策略为基准。银行按原策略回应。这里只检验指定的规则和历史策略，长期均衡仍是开放问题。

![图 C2，按厂商类型比较单独改变与共同改变后的单厂折现现金流](figures/C2.png)

## 文件和引用

- [附录源文件](appendix/main.tex)使用 XeLaTeX。在 `appendix/` 下连续执行两次 `xelatex -no-shell-escape -jobname=Online_Appendix main.tex`。发布版使用 NeurIPS 2026 的单栏标题格式。编译时会优先读取本地的 `neurips_2026.sty` 与 `KaiTi_GB2312.ttf`，缺少它们时可用 TeX Live、ctex 和 Fandol 字体生成相同结构的附录。
- [数据说明](data/README.md)解释每张表的观察单位、样本划分和区间来源。完整的向量图与 PNG 在 [figures](figures/)。
- 建议引用固定版本 [Young20050706 · marl-economic-equilibrium · v1.0.1](https://github.com/Young20050706/marl-economic-equilibrium/tree/v1.0.1)，并注明所用附录编号。
- 定价基准依据 Calvano, Calzolari, Denicolò & Pastorello (2020), [Artificial Intelligence, Algorithmic Pricing, and Collusion](https://doi.org/10.1257/aer.20190623)。这里提供本项目独立模拟的记录。MAPPO 方法参考 Yu et al. (2022), [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html)，本项目按各参与者自身收益训练。
- OpenAI Codex 辅助编程、实验分析、核验与排版。第三方依赖由各自的项目分发。
