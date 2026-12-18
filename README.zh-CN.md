# 中国商品期货｜30 分钟收益预测

[English · 正式版](README.md) · [完整指标](results/metrics.json) · [训练复核](results/retrain.json) · [在线学习与配对消融](docs/online-learning.zh-CN.md)

51 个连续合约的**合并 IC 为 0.08447410**。历史样本从 2018-01-02 08:59 至项目数据最后一分钟 **2021-02-02 02:29**。2021 年仅有部分数据。测试更长区间需要补充同口径行情，本仓库没有给出此后真实市场的成绩。

| 期间 | 预测行数 | 有效标签 | 合并 IC | MSE | R² |
|---|---:|---:|---:|---:|---:|
| 2018 | 3,419,412 | 2,918,841 | 0.09759652 | 8.959433e-6 | 0.00763383 |
| 2019 | 3,852,582 | 3,259,107 | 0.08693389 | 8.149790e-6 | 0.00656500 |
| 2020 | 3,915,511 | 3,305,493 | 0.07732347 | 1.355604e-5 | 0.00425296 |
| 2021 | 383,669 | 319,785 | 0.06044466 | 1.816409e-5 | 0.00262476 |
| 2018–2021 | 11,571,174 | 9,803,226 | 0.08447410 | 1.054043e-5 | 0.00561733 |

![月度合并 IC](results/monthly_ic.svg)

38 个月的 IC 均值为 0.09068807，总体标准差为 0.02700310，比值为 **3.35843**。最后一个月只覆盖 2 月初的部分时段。

## 核心方法之一 · 延迟标签驱动的月度在线学习

在同一批行情和相同的年度、季度预测下，用 2018 年 1 月初的月度状态贯穿全程，合并 IC 为 **0.07751940**。逐月更新后为 **0.08447410**，增量 **+0.00695470**。38 个月中有 31 个月改善、6 个月下降，首月持平。2021 年的部分样本下降 0.00044978。该结果是回顾性消融，无法据此推算交易收益或承诺后续增益。见[方法与年度结果](docs/online-learning.zh-CN.md)。

## 如何选择运行方式

1. **核对历史成绩**。在 CPU 上用归档预测和原始 CSV 独立构造标签并评分。
2. **扩展 2021 年测试**。从相同的 2021 年 1 月末状态和预训练网络出发，对比逐月更新与冻结两组。
3. **重训最终网络**。使用 2018 年前的行情、历史样本外教师预测及当时的关系图统计量。上游模型保持冻结。

## 行情格式

把累计行情放在一个目录中，每品种一份 CSV，例如 <code>AG.csv</code>。品种见 [51 个品种清单](runtime/mnt/chronological_dec15/raw_manifest.json)。排除 T、TF、TS、IF、IC、IH。仓库不分发原始行情。扩展推理时保留历史，把后续记录追加至对应品种文件，沿用原有复权与归一化基准，避免重复原数据的最后一分钟。

```text
Time,Open,High,Low,Close,Volume,Amount,Open Interest
```

时间使用交易所本地钟表，例如 <code>2021-03-01 09:05:00.345</code>。时间戳向下取整至分钟，每个品种严格升序。等待同一分钟可用的跨品种行情到齐后出预测。日期和分钟端点均包含在内。若从月中开始测试，输入仍需保留此前的月内记录及全部历史。

## 1. 在 CPU 上独立复算历史全量成绩

以下命令均在仓库根目录执行。将 BARS 指向原始 CSV 目录。每次运行使用新输出目录。服务器评分环境为 Python 3.8、NumPy 1.23.3 和 pandas 1.5.2。单独评分只需 NumPy 和 pandas。

```bash
git clone https://github.com/chenhao-zju/finance_prediction.git
cd finance_prediction
export BARS=/absolute/path/to/minDataSum
python -m pip install numpy pandas
python scripts/verify.py
python -m unittest discover -s tests -v
python scripts/select_history.py
python scripts/test.py --archive --raw "$BARS" --start 2018-01-01 --end 2021-02-02 --out runs/history
```

归档模式读取已发布的预测。评分器从原始 CSV 重建标签，逐品种逐分钟核对键，拒绝缺行、重复或额外预测。评分前后均计算预测文件哈希。若要给已有预测评分，将归档选项换为 <code>--predictions runs/history/predictions.npz</code>，并使用新的输出目录。

## 2. 扩展至更长的 2021 年区间

使用 Linux x86-64、Docker、支持 CUDA 的 NVIDIA 显卡及兼容驱动，并安装 NVIDIA Container Toolkit。复验服务器为 Tesla P100 和 PyTorch 1.13.1+cu116。运行脚本以只读方式挂载行情及原加载器需要的冻结文件。以下示例假定已补充截至 12 月 31 日的真实行情。

```bash
export BARS=/absolute/path/to/cumulative_csv
docker build -t finance-prediction:replay .
./run.sh test "$BARS" ./runs --start 2021-01-01 --end 2021-12-31 --out /runs/year2021
./run.sh test "$BARS" ./runs --mode compare --start 2021-02-02T02:30 --end 2021-12-31 --out /runs/extension
./run.sh predict "$BARS" ./runs --mode online --start 2021-03-01 --end 2021-03-31 --out /runs/march.npz
```

第一条测试沿用默认的 `--mode frozen`。**评估新增数据时推荐第二条 `--mode compare`**，它会将两组逐笔预测与指标分别保存到 `frozen/` 和 `online/`，并写入逐月记录 `ledger.json` 和配对结果 `comparison.json`。第三条只导出在线预测。单独测试在线组可用 `test --mode online`。输出目录每次必须是新目录。

两组从 2021 年 2 月开始使用同一初始状态。在线组仅在月末结算已兑现标签，最早从 3 月改变预测。即使只评估 3 月以后，也必须提供含完整 2 月在内的累计行情。2 月前两组共用历史归档。检查实际起止时间，正式测试保留默认完整预热。`--warmup 5000` 只用于快速检查。历史 38 个月的配对消融可在 CPU 上运行 `python scripts/ablation.py --raw "$BARS"`，省略 `--raw` 则只从汇总统计复算。

## 3. 训练并核对最终残差网络

```bash
./run.sh train "$BARS" ./runs --out /runs/refit
./run.sh test "$BARS" ./runs --head /runs/refit --start 2021-02-01 --end 2021-02-02T02:29 --warmup 5000 --out /runs/refit_check
```

训练需要截至 2017 年 12 月的完整原始历史，目录中更晚的数据不会进入训练。脚本重建 3,133,153 行，逐月校验键、特征、已兑现残差、监督目标和上游输入的摘要。三个检查点和差异报告写入全新目录。原服务器复验中，每轮所有参数张量与发布权重完全一致。硬件或数值库变化可能导致差异。自定义权重仅用于 2021 年 2 月起的原始行情推理。

## 模型和验证

上游包括年度表格网络、镜像 GRU、季度分布与时序网络、提升树、历史残差修正和跨品种门控。最终网络把 85 维方向输入映射到 64 维，用 53 维上下文与 8 维品种嵌入生成门控。经过 40 维隐层输出 1、5、15 和 30 个交易分钟的四个预测。

期限 h 的目标是实际收益减去教师预测的 h/30，再除以当前风险与 √h 的乘积。训练目标裁剪至 ±3。风险加权均方误差对应权重为 0.08、0.14、0.23、0.55。额外惩罚与上游信号重合的分量（0.40）及相邻期限误差的突变（0.06）。AdamW 初始学习率 0.0017、权重衰减 0.035、批量上限 8,192、种子 480。三轮预测均值恢复收益尺度后乘 0.30，每分钟修正量的横截面二范数限制为上游的 12%。

历史选型脚本仅以 2016—2017 年封存的验证统计量重算 72 个配置。2017 年 9—12 月，入选残差网络把合并 IC 从 0.11427014 提升至 0.11639344，四个月中胜出三个月。已发布区间被多次研究。早期季度模型研究曾比较测试期成绩，2020 年元旦特征重置的原始选择依据也未完整保留。这是回顾性基准。上游以冻结文件和历史教师预测提供，训练命令不从零重建所有上游网络及每月历史状态。

## 评分与文件

标签为同品种后第 30 条实际记录的收盘价除以当前收盘价再减 1。以本地时间 06:00 和 18:00 划分日夜盘。跳过短休，跨午夜夜盘保持连续。长休前或测试区间截断处最后 30 条记录的标签留空。全部分钟均保留预测，仅排除标签为 NaN 的行参与评分。跨品种、跨分钟展平后计算未去均值的余弦 IC。R² 使用标签中心化方差。IC 无定义的月份记为 null。

每次测试生成 <code>metrics.json</code>，有有效 IC 时另生成 <code>monthly_ic.svg</code>。预测文件含 <code>timestamp_minute</code>（从 1970-01-01 起算的本地钟表分钟数）、<code>symbol_id</code>（从零索引）、<code>symbols</code> 及 <code>prediction</code>（小数收益）。可用 <code>numpy.load(..., allow_pickle=False)</code> 读取。

[runtime](runtime/) 保留原目录结构以兼容既有加载路径和哈希校验，请从上文入口运行。[checkpoints](checkpoints/) 保存 1 月末状态，[training](training/) 保存当时可用的教师预测与图统计量，[results](results/) 保存预测和诊断记录。加载可信的 PyTorch 和 pickle 文件前请核对文件哈希。TabM 与数值嵌入实现的许可保存在 [vendor 目录](runtime/mnt/codes/futures_tabm_official_v1/vendor/)。

**验证范围**。原 Linux GPU 环境已完成历史复算、三轮重训及模拟 3 月追加测试。2 月重建预测与档案的最大差异为 2.33e-10。追加 4 条模拟记录并截取前 3 条，原 18,239 条 2 月预测保持不变。Docker 封装尚未在独立的干净主机上验收。
