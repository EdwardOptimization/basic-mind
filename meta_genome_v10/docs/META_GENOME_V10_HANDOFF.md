# Meta-Genome v10 · 2D 离散线交接

**2026-12-14，D154 停止。六人场通过手工冠军门禁，单机未过，长廊组合记忆未过。** 已封存证据，不自动进入下一轮。未向三维线注入权重或修改发布仓。

|登记比较|单机|六人同场|
|---|---:|---:|
|main 对 tuned，每生繁殖盈余|29,041.76 对 28,338.66|10,303.46 对 8,970.54|
|差值、同时下界|+703.10，−371.74|+1,332.92，+298.50|
|胜簇、校正 p|9/16，1.000000|13/16，0.047302|
|首次换律前净额差|−794.40|−218.37|
|首次换律后净额差|+1,496.62|+1,551.97|
|相反远提示 b 配对首试正确率|25.93%|25.84%|
|换律后撞墙占比，v9 → v10|62.66% → 11.37%|62.40% → 11.59%|
|长间隔静默原迹保留、有效、实读|20、18、3 / 151|14、13、0 / 143|

能量单位为卡。比较只取同一世界、实际相遇的对手。前后段按物理账单计，合并还需加寿终盈余截零差。时间差分和记忆事件不参与选育。16 个创始簇配对，三种换律日程等权，62 项构成同一校正族。六人场对 tuned 的单侧校正 p 来自 50 / 65,536 × 62，接近显著边界。手工基准限于事前指定的 32,768 行网格，稳态松弛分子仅含 0 和 64，演化冠军为 92–96。不能据此声称胜过任意手工程序。

## 可移交的证据

- **已通过两场的同史检验。** 同时去掉未选负估值松弛与受阻累积，盈余减少 21,997.54 / 8,587.24 卡，整趟 56 连撞从零恢复至 43,869 / 31,899 趟。对伤害恢复普通步长和后继信用，盈余减少 10,612.34 / 3,882.33 卡。完整体 484,396 次换律后非致死伤害提交，没有一次抬价。两项均为组合切除，不能拆成单个子操作的独立效应。禁后继、恢复回音、单工作位也均显著损失。
- **结构与回收 6/6。** 从一颗受精卵发育，复杂相对安逸场多 18.29 颗付租细胞和 15.01 条边。转安逸后相对禁回收节省 111.33 B 本体与 8.92 B 边，盈余多 45.04 卡。静态私池仍为 1,920 B。两场合计独立对手 7/14、同史切除 12/34、寻址 0/4、记忆 0/4，连同结构共 25/62。
- **不能作为成功方案移交。** 独立禁突触和限单源的两场优势没有延续。0/64 个冠军掩码归零，但趟初静默细胞从 v9 的 4.60 / 4.90 降到 0.118 / 0.113。两场 39,699 次合格末锁首发仅 181 次双读，b 在双读时从静默胞传入为零。运动专门化、写入窗口不足和末锁寻址各有损耗。保持期操作在合成测试可防覆盖，移除保持期或稳定接线均未显著改变盈余。现有证据只支持这些 2D 条件下的结果。

## 程序、证据和边界

[预登记](../results/fast_track/embodied_cell_evolution/development_d151_20261214_v10/HOLDOUT.md) · [工程门](../results/fast_track/embodied_cell_evolution/development_d151_20261214_v10/REPORT.md) · [402,653,184 次计分出生](../results/fast_track/embodied_cell_evolution/development_d152_20261214_v10/REPORT.md) · [手工网格](../results/fast_track/embodied_cell_evolution/development_d153_20261214_v10/REPORT.md) · [全部门禁](../results/fast_track/embodied_cell_evolution/development_d154_20261214_v10/score/gates.csv) · [正式报告](../results/fast_track/embodied_cell_evolution/development_d154_20261214_v10/REPORT.md) · [机制证据](../results/fast_track/embodied_cell_evolution/development_d154_20261214_v10/MECHANISM.md) · [异常与运输回执](../results/fast_track/embodied_cell_evolution/development_d154_20261214_v10/RECEIPTS.md)

[部署承诺](../results/fast_track/embodied_cell_evolution/development_d153_20261214_v10/FROZEN.json) 覆盖 [全部基因](../results/fast_track/embodied_cell_evolution/development_d153_20261214_v10/programs.npy)、[制度](../results/fast_track/embodied_cell_evolution/development_d153_20261214_v10/modes.npy)、[16 份主程序](../results/fast_track/embodied_cell_evolution/development_d153_20261214_v10/v10.i8) 及 [观察器](../results/fast_track/embodied_cell_evolution/development_d153_20261214_v10/observer/OBSERVER.md)。每份 120 B 有符号 DNA，主程序文件 SHA256 为 `b2d76ef1a425fc3738afb5bc8a0c654c4445a2c4689cd8f03641b65761d140f0`。每次出生清空历史，外循环仅用每份程序所有出生的 Σ max(E末−E初,0)。

RTX 5080 与复用的 A100 主责 84 与 44 条谱系，四条金丝雀 1,024 代三端一致。D153 云端上传后断线，查明运行目录尚未建立，同一会话核对并执行原包，两轮共享簇逐项相同。D154 自测先修正旧随机通道断言。独立分母复核工具另修正世界编号常量，原件保留，未改正式输入或计分。第 0 簇全量、跨机 49 个样本块、本机 30 线程 79,849,728 个位置逐字段及全池、128 条冻结观察流均零差异。两架构六种路径每阶段均 0 B 栈帧和溢出。上游按顶层模式、已有清单自身与发布 HEAD `83df666` 核对。保留现有 A100 会话。

### 离线复核

在含原始分片的本地工作区根目录运行。完整复查需要 Python、NumPy 和 C++17。观察器只需 Python 标准库和 C++17。

```bash
python3 -B fast_track/embodied_cell_evolution/development/mg10/recheck10.py
base=results/fast_track/embodied_cell_evolution
python3 -IB "$base/development_d153_20261214_v10/observer/mg10_shadow.py" "$base/development_d154_20261214_v10/local/terminal.z"
```

详见 [实现与复核范围](../fast_track/embodied_cell_evolution/development/mg10/README.md)。可复算全部分数、判定和诊断表。未保存的逐拍全池以在线比对记录和分段哈希为证，离线复核不会重新部署个体或启动 GPU 任务。
