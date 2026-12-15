# 同质单受精卵 · Phase 8C

从保有上游档案的工作区根目录执行离线复核。

```bash
python3 -B homogeneous_zygote_v5/phase8c/recheck_8c.py --readonly --full
```

依赖 Python 3、NumPy、g++ 的 C++17 与 OpenMP 支持、libclang 和可写的系统临时目录。若系统未登记 libclang，可用 `LIBCLANG_PATH` 指向共享库文件。复核不需要 CUDA、Colab 或联网，所有临时编译产物均写到系统临时目录。禁止以 `-O` 禁用 Python 断言。

## 读数顺序

1. [交接](../../docs/V5_PHASE8C_HANDOFF.md) 解释实验单位、统计判据和外推边界。[预登记](../../results/homogeneous_zygote_v5/phase8c/EVAL_PLAN.md) 给出样本分配与冻结顺序。
2. `protocol.py` 校验开发输入和参与正式选拔与统计的文件。正式选育、冠军和留出归档分别受三个独占标记保护。验证旧结果时只用 `recheck_8c.py`，不用重新发起训练或主评测。
3. `evolve.py` 和 `match.hpp` 决定三臂共同的场景、出生和选择日程。`pedigree.py` 从初始种子和记录的总分重建所有亲代，交叉核对两卡及 CPU 第四岛的完整回执。在线全岛复算和离线分层抽检分别记录。开发期的 DNA 不作创始个体。
4. `design.py` 的 `layout` 与 `panels.py` 的 `DT` 给出 `worlds.i64` 的顺序和字段类型。文件按小端有符号 64 位整数直接排列，每场取焦点，换座直接赛保留四席。用 `design.load` 解析。离线完整复核以封存 DNA 从出生逐场重建这份字节流。
5. `inference.py` 和 `stats.py` 是唯一确认性分析。`supplemental.py`、`reach.py`、`discrete_audit.py`、`overview.py` 只读同一批记录，补充发育、容量约束、离散精确概率与图形。补充读数不改检验族或通过标准。

## 执行备注

冻结后的 `scalar.py` 脚本入口漏导入 sys，首次 CLI 调用在解析 argv 时退出。该次训练保留了原始流，直接调用同文件的 `run` 完成整岛复算。原 `train_pair.py` 因检查第一次 CLI 的退出码而未自动下载回执。`operations.py` 记录可重复的显式参数入口，以及后续下载、人口哈希重建与决选流程。运行时调用 `pedigree.cross`，避开了该文件同样未导入 sys 的命令行入口。以上包装不修改冻结文件。离线核验通过函数入口读取凭证，无需任何远程会话。

合取判定与复核完成是两个字段。即使科学门槛没有全部满足，可复现的负结果仍应通过完整性复核。
