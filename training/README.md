# 从头训练的入口与适用范围

复算已发布数字请先看[根目录说明](../README.md)。这里保留用于生成主要实验的核心模拟器、训练与评估程序。完整训练耗时、占用磁盘且需要匹配的 GPU，快速核验不会启动训练。每组使用独立的工作目录，建议先从一场原文复现开始。

## 环境与工作目录

原训练环境为 Windows、Python 3.12、NVIDIA GPU、PyTorch 2.11.0+cu128。先在适合本机驱动的环境中安装 CUDA 版 PyTorch，再安装本目录的 [其余训练依赖](requirements.txt)。CPU 可运行原文单场试验和根目录的复算、绘图。不同硬件、依赖、并行批次及浮点误差可能改变训练轨迹。

下面使用 PowerShell。从解压后的仓库根目录运行配置段，再按需执行各小节。请在 OneDrive 以外的独立目录中工作，保留充足的本地空间。只恢复自己在该目录生成的检查点。切换代码或依赖版本后使用新的工作目录。

```powershell
$train = (Resolve-Path -LiteralPath 'training').Path
$run = Join-Path $env:LOCALAPPDATA 'marl-runs-v1'
New-Item -ItemType Directory -Path $run -Force | Out-Null
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:NUMBA_CACHE_DIR = Join-Path $run 'numba'
$env:MPLCONFIGDIR = Join-Path $run 'matplotlib'
python -m pip install -r (Join-Path $train 'requirements.txt')
```

## A1　价格基准

```powershell
Set-Location -LiteralPath (Join-Path $train 'pricing')
python -B reference.py --work (Join-Path $run 'reference') --count 1
```

单场输出为 `reference/original/10001/finished.json`，可与 [benchmark.csv](../data/A/benchmark.csv) 第一行比较。改用 `--count 1000` 可运行从 10001 开始的完整基准。程序检查已完成记录。扩展市场的四算法实验另外运行：

```powershell
$price = Join-Path $run 'pricing'
python -B sweep.py --group table --slots 5 --work $price
python -B sweep.py --group neural --slots 9 --work $price
python -B verify.py --work $price
python -B -c "from pathlib import Path; import sys, summarize; p=Path(sys.argv[1]); summarize.build(p,p/'publication')" $price
```

单期取当期利润，重复定价观察上期双方报价。每次使用 7,680,000 个市场期。每种算法先在开发种子上排序，再用留出的独立训练种子比较。四算法结果来自调参实验，不与原文 1,000 场合并。详细搜索范围和种子生成见 [sweep.py](pricing/sweep.py)。

## A2–A3　企业记忆

```powershell
Set-Location -LiteralPath (Join-Path $train 'memory')
$env:MEMORY_RUN = Join-Path $run 'memory'
python -B -m memory_phase3.pipeline
python -B -m memory_phase3.audit_dynamics price
python -B -m memory_phase3.audit_dynamics credit
python -B -m memory_phase3.patterns
python -B -m memory_phase3.prefix
python -B -m memory_phase3.regime
python -B -m memory_phase3.results
```

[参数协议](memory/protocol.json)列出窗口、开局、种子和配置。pipeline 训练各模型和偏离回应，regime 比较初始历史，results 生成统计表。复验同时含纯定价与赊账，A2、A3 仅用纯定价。记忆实验的稳定性在 64 个正常历史和 64 个扰动历史上评估，与 B2 一期模型的状态网格不同。

## B1–B2　固定费用下的赊账竞争

```powershell
Set-Location -LiteralPath (Join-Path $train 'credit')
$env:CREDIT_RUN = Join-Path $run 'credit'
python -B -m credit_phase2.pipeline
```

只计算单期理论基准可单独运行 `python -B -m credit_phase2.game`。对照 [theory.json](credit/theory.json) 和 [训练协议](credit/protocol.json)。完整入口先计算理论与候选支持集，随后训练、选参和复验，末尾汇总并生成到达状态的诊断。核验表采用 expanded 选参组。表格法和神经策略分别用离散与连续报价。

## B3　资金成本、开通费与赊购需求

```powershell
Set-Location -LiteralPath (Join-Path $train 'funding')
$env:EXPERIMENT_RUN = Join-Path $run 'funding'
python -B econ_train.py first --test
python -B econ_eval.py first --workers 4
python -B check_first.py
python -B econ_train.py more --width 512 --reinforce 512
python -B econ_eval.py more --workers 4
python -B econ_eval.py verify --workers 4
python -B aggregate.py all
python -B crosscheck.py
```

此入口运行原始大网格。完整任务表、理论网格与逐候选检查量在 [inputs](funding/inputs/)，训练和评估写到 EXPERIMENT_RUN。汇总写入训练目录下的 publication。图 B3 使用 funding 子集和两种单店分工都可行的非对称市场。内存有限时可减小批次。只需重画图表时请用根目录的脚本。

## C1　预热与双奖励训练

```powershell
Set-Location -LiteralPath (Join-Path $train 'chain')
$chain = Join-Path $run 'chain'
python -B -m market_factorial.long_pilot --output (Join-Path $chain 'pilot') --device cuda
python -B -m market_factorial.long_batch --output $chain --phase develop --device cuda
python -B -m market_factorial.long_batch --output $chain --phase matrix --device cuda
```

开发种子固定模仿课程，在每类一至三家的布局中分别预热六次。同一预热策略分给股东实收和扣息经营现金流两组。每组训练 5,000 轮，每轮 96 个市场、每个市场 32 期。代码保留原有课程验收和账本检查，完成后保留各组原始评估，省去依赖本机历史比较目录的报告导出。

## C2–C3　协调与退出

C2 的公开入口从[两批逐厂现金流](../data/C/coordination.csv)开始。冻结 5,000 轮和 2,500 轮策略做交叉比较的历史回放没有打包权重。逐厂收益、单改、共同调整和跟进的差值由 [verify.py](../replication/verify.py) 直接重算。C3 的开局资产对照从[逐种子统计](../data/C/resources.csv)开始。两项补充诊断均不承诺从头生成原始路径。

退出实验采用独立的模拟器快照。执行以下命令可重新生成三家预热、在 2,500 轮分叉并评估即时冲击。

```powershell
$exitRun = Join-Path $run 'exit'
Set-Location -LiteralPath (Join-Path $train 'exit/scf_model')
foreach ($seed in 101..106) {
    python -B -m market_factorial.long_fit --output $exitRun --copies 3 --seed $seed --device cuda
}
Set-Location -LiteralPath (Join-Path $train 'exit')
python -B batch.py --work $exitRun --stage all --slots 2 --device cuda
```

公开入口用重新生成的预热权重，直接重训对照分支，省去本机旧权重与终点缓存复用。评估写入 `evaluation/<seed>/`，即时冲击保存为 `shock.npz`。C3 图左侧使用第 2,500 轮冻结策略、共同账本和随机流。右侧是另一组开局资产实验，不能用退出分支充当开局对照。

## 复现边界

各目录保留研究时使用的独立代码版本，依赖的本地模块也在相应目录。公开版移除了本机归档、历史检查点和部分旧报告生成步骤。可在无训练环境中核验全部代表性点估计并重画七张图。本次发布验证包含核心模块导入、一个原文基准种子及单期赊账理论求解。完整 GPU 重训未在发布时重复执行。
