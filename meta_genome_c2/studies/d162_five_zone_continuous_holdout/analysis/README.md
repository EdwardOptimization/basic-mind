# Continuous Meta-Genome c2 · D159–D162

本目录为一次已完成的预登记实验。对照 D159 的工程夹具与 D162 的终验成绩时，请区分人工指定的可表达性测试与完整外循环选出的程序。合成回归通过，盲测主组没有表现出稳定的长程异或能力。

## 离线复核

从 basic_mind 根目录运行，环境为小端 Linux、Python 3.12、NumPy 2.4、g++ 13、OpenMP 与 ASan/UBSan。全量核验需本地可执行临时目录和数 GB 空闲内存。只需本实验的源目录、四个结果目录和 docs 下的 c2 交接文档。无需网络、Colab、CUDA 或旧代归档。

```bash
python -Bu fast_track/embodied_cell_evolution/development/cmg2/recheck_c2.py --full --readonly
```

- 默认复核 SHA256SUMS 的文件全集和内容、反向解包摘要、编译收据、冻结次序、代次账本、网格排名、原观察器、统计与报告。`--readonly` 另强制文件 0444、目录 0555。Git 导出可能不保留这些位，届时省略该参数。
- `--full` 还会重新编译和运行消毒器单测、D159 探针、D160 入选 DNA 与训练主组的首末代个体复演、观察器反例、D162 三行抽样的全部事件和身体摘要。已留存的 GPU 与 CPU 原始比较在运行时逐字节进行，离线用独立标量重新生成，核对块承诺。四条三端谱系使用已保存的逐代核验收据。全量复核不重做四亿次选育。
- `--results` 指向四个 `development_d*_20261214_c2` 目录的共同父目录。禁止 Python 的 `-O` 优化。脚本默认从本文件定位项目和结果，重新生成的材料写入临时目录。
- 只想回放真实终验流时，运行以下独立观察器。它只需要 Python 标准库和 C++17。

```bash
R=results/fast_track/embodied_cell_evolution
python -IB "$R/development_d161_20261214_c2/observer/cmg2_shadow.py" \
  "$R/development_d162_20261214_c2/local/terminal.z"
```

## 代码索引

- HOLDOUT.md 是事前登记，BODY.md 说明感觉、分裂门、连续控制、TD 和能量，GRID.md 说明手工网格。D159–D162 结果各有带本阶段源码的 src 子目录。D162 的 analysis 是冻结执行入口以外的复算、说明和报告代码。
- wire.h 定义整数布局，brain.h 和 motion.h 为在线控制器和接触积分。scalar.h 和 physical_ref.h 独立实现标量状态变化。meadow.h 与 pasture.h 负责训练族，vault.h 与 vault_ref.h 仅供冻结后的正式留出。
- 终验前的 PROTOCOL162.md 将末 c 至物理接触的步数下限 9 写成了中间空白步数。扣除接触拍后中间至少 8 步，详见 D162 的 MECHANISM.md。原设计和源码快照按原文保留。
- score162.py 和 rescore162.py 分别计算与重核 48 项检验。analysis162.py 和 recruit162.py 读取能量、行为及观察器轨迹。contrast162.py 和 trace162.py 仅在同一批记录和承诺过的抽检块上分析共同到达、首分裂上界和安逸场轨迹，不改动原验收。
- 线上 worker 仅为运行时归档，离线复核不调用它。请保留已持有的 GPU，避免重开盲测。
