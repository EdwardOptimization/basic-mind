# D186 运行凭据

## 时间与隔离

D185 完成程序、权限、DNA 和独立观察器的只读冻结后，D186 在 2026-12-15T02:54:12.498718089Z [登记输入](logs/unlock.txt)。后续建立终验地形。[地形自检](logs/geometry.txt)、[清单](logs/register.sha256)与[设计](design.json)均在唯一一次主跑前完成。[终验锁](logs/final.lock)的时间为 2026-12-15T02:55:42.902413315Z。时间为两台主机的 UTC 时钟，未使用外部公证服务。

|端点|主跑簇|开始 UTC|主跑秒|样本与核验秒|编译|
|---|---|---|---:|---:|---|
|rtx|0–9|2026-12-15T02:56:18.673+00:00|18.283|270.338|[6/6 零栈与零 spill](local/build_gpu.log)|
|a100|0、10–15|2026-12-15T02:58:10.337+00:00|23.259|451.730|[6/6 零栈与零 spill](cloud/out/build_gpu.log)|

**调度偏差。两卡 D186 主计分重叠 0 秒。** 初次同时提交时，云端在检查 IDLE 后、上传前退出，随后状态查询仍显示上轮 D185 的 BUSY。保留了[首次输出](logs/colab.initial)。[只读设备探针](logs/device_probe.log)确认 GPU 为空闲，原会话随后恢复 IDLE。同一只读请求与输入在 2026-12-15T02:57:22.375839775Z 提交，输入摘要、随机数与清单均未更改。[上传记录](logs/colab.log)只有一次上传和一次 worker 启动。最初双端调度脚本因首次云端检查返回非零，本机进程照常运行。两端主计算启动相隔 111.665 秒。云端主计分与本机抽检时段交叠 23.259 秒，两端抽检时段交叠 153.697 秒，均为流程墙钟区间，包含主机比对与哈希。见[独立时间核对](logs/timing.json)。未再执行计分以追求同时启动。A100 只用既有 bm-cell-a100。两卡各执行一次分配到的主跑，再按事前登记地址提取核验流。盲测成绩只取去重后的首份。见[本机日志](logs/run.log)、[远端日志](cloud/out/worker.log)与[传输记录](logs/colab.log)。

## 证据覆盖

- [盲审计数](audit.json)覆盖 7,152 个未见世界、786,816 条席位生命、2,911,316,685 步实际出力，包含竞争者和同史分叉。整簇 0 七个面板各座位的终身账目逐字段互核。全部 112 个分层样本块各自按八个时间片对齐摘要。
- RTX 5080 与本机 30 线程 C++17 在内存对照 128 个当拍字段及 2044 字节全池，A100 对同一批次给出相同字节流的分块 SHA256。初检真实动作 74,772,908，顺序补足后共 74,772,908，差异 0。休息、死亡、补齐位置均不充当真实出力。共同前史 29,284,992 席位拍逐位相同。[补块记录](supplement.json)。
- [冻结观察器](logs/shadow.json)重放 128 条实流，共 1,002,496 个时钟位置，差异 0。另在临时构建中删除模拟器私有字段名与调度入口并改用快速控制器，检查重放不依赖它们，见[遮蔽对照](logs/boundary.json)。
- [原始账本复算](logs/raw.txt)、[门禁合取复算](logs/conjunction.json)、[接触总数](logs/pressure.json)与[边界样本](logs/gate_edge.csv)保留全精度输入。抽检范围外未逐拍导出大体积快照。重放只核验原有计分世界，无追加科学样本。

## 上游与离线核验

[前序清单摘要](logs/predecessors.sha256)链到 D183–D185。开炉与收尾的[上游指纹](logs/upstream_final.json)一致。公开仓固定在 `23da809ea389f5b43100507393ce56c333b99a77`。D1–D182 与 cmg1–cmg7 比较顶层权限及已有清单自身摘要。三维目录与总纲等 390 个文件逐一核对摘要，另跑 7D-2 原 SHA256SUMS。云端会话状态见[收尾记录](logs/session_final.txt)。

仓库根目录执行 `python -B fast_track/embodied_cell_evolution/development/cmg8/recheck_c8.py --readonly --full`。需要 Python、NumPy、C++17、OpenMP 和 sanitizer，复核写入临时目录，不需要 CUDA 设备或 Colab。核验涵盖已存证的三端结果、遗传归属、抽样标量重演和统计重建，不能从结果文件证明采样范围外的一切中间计算。科学阴性不会使工程命令报错。

|文件|SHA256|
|---|---|
|[inputs/FROZEN.json](inputs/FROZEN.json)|`eb5a5c16a1e0a620a65db38e40658927cb269ab9fdb7bb39208787c7eb8b8fe6`|
|[inputs/c8.i8](inputs/c8.i8)|`3853338e1c1a63e466b86429fa16f1add9817981b1e5a333e6e88f636b8da85c`|
|[design.json](design.json)|`9afc22e664d111aec28261eb495723998c94094af6e983955bf755540e549965`|
|[logs/register.sha256](logs/register.sha256)|`6ec1cdaac8b273110c2809c233d3e610ca76decdbd9b4869800ea5643fa9c05e`|
|[logs/upstream_final.json](logs/upstream_final.json)|`30bbd5511bfa5bfec461659d3c87f58ed0da3693d6abe8c897a51405414e26a9`|
|[local/blocks.json](local/blocks.json)|`f89eaf8a1d7111661a95fc4a2dd3c5cad762a3cfacd864b2bc97c6793992c6e8`|
|[cloud/out/blocks.json](cloud/out/blocks.json)|`0edf937c2ad1b6fd2ab1be295a711364a38dc42a45d20e1b72263abc46f734db`|
|[local/spot.json](local/spot.json)|`305e290e773bfcc35536f877f7332a9b34ff9f281856ad6105bc6bc930f0caed`|
|[local/terminal.z](local/terminal.z)|`f6b0d29e899732bcd1a092960d33b1459edb2b0f48630f6b8fc481bc96baf8f2`|
|[score/tests.json](score/tests.json)|`d5b982b12b33e9cf81673ec91ab16304d84957d3448146af6924ecdebc51f1a8`|
|[score/gates.csv](score/gates.csv)|`75d3438c34d9e386210a8526fe7e537ef6416049591a923578d934386ef7618f`|
|[score/graduation.json](score/graduation.json)|`67beb20d97f71f5e89d9204d2f88db9b11b65b0b1e8601a5f3e55c8b12bdc2b5`|
|[logs/handoff.sha256](logs/handoff.sha256)|`7dbe0bbee9b5e21a5d1a3a67b16e48eca6d6fd2f0d19dd87838e64f3de6f1184`|
