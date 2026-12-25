# 数据、分母和图表对应关系

所有表均为 UTF-8 CSV，只使用本研究的模拟记录。空单元格通常表示该指标在该环境中没有定义，例如单期市场没有后续降价响应。金额以模拟市场中的元计。独立训练单位是训练种子。相同实验中用同一编号做配对，不把评估路径或同一市场里的多家企业当作额外的训练种子。

运行 [核验程序](../replication/verify.py) 得到主要数值。修改本地研究副本后可用 `--skip-hashes` 跳过版本文件检查，数值断言仍生效。原始权重与全部训练日志没有纳入发布包。

## A　重复定价和记忆

| 编号 | 表 | 记录与复算方式 |
|---|---|---|
| A1 | [benchmark](A/benchmark.csv) | 1,000 场原文参数下的独立复现。对 profit_gain 取均值。cycle=1 为固定报价，symmetric_fixed 标记两家同价。one_action_on 检查路径上的一次改价，on_nash 是允许长期改变策略的另一项检验。 |
| A1 | [pricing](A/pricing.csv) | 原始参数搜索的留出复验，只取入选组。每行一个算法、市场与训练种子。共 368 行。price、profit 为单厂均值，delta 是标准化利润增益，gain 取两家中较大的每期等价改策收益。 |
| A2 | [memory](A/memory.csv) | 480 个角色记录，键为 market、algorithm、memory、role、seed。fixed 与 tuned 共享同一格号时复用同一次训练。按 role 分开统计。price 为纯定价，credit 含赊账。 |
| A2 | [memory_intervals](A/memory_intervals.csv) | 固定训练参数的配对差。comparison 左减右，delta 乘 100 后为百分点。原实验按种子重抽样 10,000 次，lo 和 hi 为百分位区间。 |
| A3 | [opening_paths](A/opening_paths.csv) · [opening_seeds](A/opening_seeds.csv) | 2 个窗口 × 12 个种子 × 512 条路径。每个价格为预热 256 期后连续 512 期的均价。用路径表重算逐种子汇总。 |

纯定价扩展的质量、差异化、成本为 2.10、0.26、1。A1 的 cut_now、rival_next、cut_pv 分别是实际降价后首期利润差、对手次期价差和 256 期折现利润差。每个种子先合并两家有效路径，再等权平均。gain 则允许每期调整，不与累计差直接比较。A1 与 A2 使用不同复验批次，不能把同一算法的小幅差异解释为记忆处理效应。

A3 的 base 为随机开局。earlier_swap 只置换前七期记录，noise_swap 只置换后续抽样。cold_low 和 cold_high 分别令早七期双方报价为 1.50 和 2.00 元，最后一期同为 1.75 元。高价定义为均价严格超过 1.75 元。该分界和指定开局诊断在看到双峰分布后设定。

## B　赊账市场

| 编号 | 表 | 记录与复算方式 |
|---|---|---|
| B1 | [competition](B/competition.csv) | 736 条入选组的复验记录。按 algorithm、market 和 seed 匹配 open 与 closed。重复市场使用 repeated。sales 的分母为所有潜在顾客。 |
| B2 | [coordination](B/coordination.csv) | 12 个 MAPPO 训练种子。initial8 只示意第一条路径的八期行为。kind 根据整段路径分类。sample_stable 与 full_stable 分别检查到达样本和预设网格。 |
| B3 | [funding_grid](B/funding_grid.csv) | 121 个单期市场 × 2 个算法。pure_profiles 中 A、B 为唯一开通店，A&#124;B 表示 A 单开、B 单开均可，neither 为均关，none 为没有找到纯策略解。 |
| B3 | [funding](B/funding.csv) | 只保留两种分工均成立且收款现值系数不同的 30 个市场。每个市场每种算法各 4 个筛选种子，含两店互换的情形。 |
| B3 | [validation](B/validation.csv) | 另取 16 个代表市场、2 个算法和 12 个新种子。T01_S200 与 T04_S200 对应赊购占比 20% 下的一期与四期账期。这批检验不覆盖全部 30 个非对称市场。 |

pv_A、pv_B 越高意味着资金成本越低。pA、pB 是各自开通的边际概率，a_only、b_only 是各店独自开通的联合概率，one 为两者之和。图 B3 右侧在每个市场内对独自开通概率取四种子平均。match 按原实验对理论候选解的误差判别，纯策略与对称混合策略另列。每种算法的配置固定，REINFORCE 的第 20 组与 B1 单期主结果的第 44 组不同。

## C　供应链探索

| 编号 | 表 | 记录与复算方式 |
|---|---|---|
| C1 | [warm](C/warm.csv) · [paired_warm](C/paired_warm.csv) | 前表记录三种布局各 6 个种子的预热验收。后表记录每类三家时 12 项行为达标率和独立短期测试产量。每个行为先等权汇总正反两类情景，再对 12 项等权。 |
| C1 | [curves](C/curves.csv) · [rewards](C/rewards.csv) | 前表将每轮成品产量按连续 100 轮分段，按期初成品厂数折算。后表保留基准开局。payout 为股东实收，ocf_after_interest 为扣息经营现金流。每组 6 次训练，每个种子 192 条路径。 |
| C2 | [coordination](C/coordination.csv) | 2 个实验 × 12 家企业 × 6 个种子，共 144 行。每行已对 96 条行情取均值。rule 为调整一条规则，rewind 为改用第 2,500 轮策略。 |
| C3 | [exit](C/exit.csv) | 从逐种子冻结冲击记录提取第 1、8、32、128 期的当期差。所有 192 条路径均进入每个种子，以干预减对照。 |
| C3 | [resources](C/resources.csv) | 6 个种子 × 3 种开局。base 为三家各 20 元，same_firm 为两家各 20 元，same_total 为两家各 30 元。profit_per_firm 为单厂利润，market_units 为市场总产量，均按每百期计。 |

C2 以三家成品厂为例，先在每个种子内对 C1、C2、C3 等权，再跨种子取均值。base 为无人改，alone 为仅本厂改，others 为仅本厂不改，all 为全体改。单改收益是 alone − base，共同调整收益是 all − base，跟进收益是 all − others。同一实验内配对，两个实验用不同行情，银行继续按第 5,000 轮策略响应。早期筛选中 A 类也曾试过统一压价，因一家均值下降，改用最低接单价后换行情复验。两次沿用同一批训练种子。

[奖励差值区间](C/reward_intervals.csv)、[收益矩阵区间](C/coordination_intervals.csv)、[调整收益差区间](C/coordination_effects.csv)、[开局资产配对区间](C/resource_intervals.csv)和[退出区间](C/exit_intervals.csv)保留原实验的 95% 区间。快速脚本核验的是点估计。未公开全部逐路径重抽样输入，不能从这些均值还原原区间。C2 的单元格区间也不能直接相减作为差值区间。
