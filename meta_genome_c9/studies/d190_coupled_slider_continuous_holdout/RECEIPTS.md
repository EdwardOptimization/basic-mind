# D190 运行凭据

## 时间与隔离

D189 完成程序、权限、DNA 和独立观察器的只读冻结后，D190 在 2026-12-15T04:19:11.398150989Z [登记输入](logs/unlock.txt)。后续建立终验地形。[地形自检](logs/geometry.txt)、[清单](logs/register.sha256)与[设计](design.json)均在唯一一次主跑前完成。[终验锁](logs/final.lock)的时间为 2026-12-15T04:20:01.422804019Z。时间为两台主机的 UTC 时钟，未使用外部公证服务。

|端点|主跑簇|开始 UTC|主跑秒|样本与核验秒|编译|
|---|---|---|---:|---:|---|
|rtx|0–9|2026-12-15T04:21:36.000+00:00|16.710|256.236|[6/6 零栈与零 spill](local/build_gpu.log)|
|a100|0、10–15|2026-12-15T04:21:36.000+00:00|23.959|451.957|[6/6 零栈与零 spill](cloud/out/build_gpu.log)|

两主分片使用同一计时屏障。[轻量连接检查](logs/link.log)确认既有 bm-cell-a100 会话、设备和空闲状态。两个计分流程实际起点相差 0.000063 秒，主计分重叠 16.710 秒，抽检重叠 248.987 秒。按各自系统时钟估算，区间含主机侧的处理和哈希时间，不能解释为纯内核占用时间。见[时间复算](logs/timing.json)、[本机日志](logs/run.log)、[远端日志](cloud/out/worker.log)与[单次传输记录](logs/colab.log)。双方各执行一次登记主跑，簇 0 只计一次，其余复演只核对原输入。

## 证据覆盖

- [盲审计数](audit.json)覆盖 7,152 个未见世界、786,816 条席位生命、2,931,977,352 步实际出力，包含竞争者和同史分叉。整簇 0 七个面板各座位的终身账目逐字段互核。全部 112 个分层样本块各自按八个时间片对齐摘要。
- RTX 5080 与本机 30 线程 C++17 在内存对照 128 个当拍字段及 2044 字节全池，A100 对同一批次给出相同字节流的分块 SHA256。初检真实动作 72,831,990，顺序补足后共 72,831,990，差异 0。休息、死亡、补齐位置均不充当真实出力。共同前史 29,284,992 席位拍逐位相同。[补块记录](supplement.json)。
- [冻结观察器](logs/shadow.json)重放 128 条实流，共 1,002,496 个时钟位置，差异 0。另在临时构建中删除模拟器私有字段名与调度入口并改用快速控制器，检查重放不依赖它们，见[遮蔽对照](logs/boundary.json)。
- [原始账本复算](logs/raw.txt)、[门禁合取复算](logs/conjunction.json)、[接触总数](logs/pressure.json)与[边界样本](logs/gate_edge.csv)保留全精度输入。抽检范围外未逐拍导出大体积快照。重放只核验原有计分世界，无追加科学样本。

## 上游与离线核验

[前序清单摘要](logs/predecessors.sha256)链到 D187–D189。开炉与收尾的[上游指纹](logs/upstream_final.json)一致。公开仓固定在 `e6fa75c88c6b52512f8d30b1f53928750a2d202c`。D1–D186 与 cmg1–cmg8 共 194 个上游目录，核对顶层权限和 193 份既有清单自身摘要。D19 没有原始清单，只比顶层权限。三维目录与总纲等 390 个文件逐一核对摘要，另跑 7D-2 原 SHA256SUMS。云端会话状态见[收尾记录](logs/session_final.txt)。[协议逐文件核对](logs/parity.json)使用 [c8 源清单](logs/c8_sources.sha256)重建因运行编号或模块导入名不同而变化的摘要，物理和能量文件直接逐字节对齐。

仓库根目录执行 `python -B fast_track/embodied_cell_evolution/development/cmg9/recheck_c9.py --readonly --full`。需要 Python、NumPy、C++17、OpenMP 和 sanitizer，复核写入临时目录，不需要 CUDA 设备或 Colab。核验涵盖已存证的三端结果、遗传归属、抽样标量重演和统计重建，不能从结果文件证明采样范围外的一切中间计算。科学阴性不会使工程命令报错。

|文件|SHA256|
|---|---|
|[inputs/FROZEN.json](inputs/FROZEN.json)|`0d6f78a22af0bd1ddff7920dc64cedfb4736583b3a5b48a3d0051d347bbdd4bb`|
|[inputs/c9.i8](inputs/c9.i8)|`05c100debb66d90a0f2817f6d8fd138a7cabef006b368386b7ad2fff1cb0c5db`|
|[design.json](design.json)|`5ada55fbcb453c9b0bcd4a06a5cc0fe473fef79634caa59eba3d23f2abbe9f0b`|
|[logs/register.sha256](logs/register.sha256)|`0107bd10acf848b51bc6fd9dbf5e0a078cc8ea2fa430efac03fbd1b1f851e114`|
|[logs/upstream_final.json](logs/upstream_final.json)|`6664d19da578959bf9ecc5f7ae37b9ece61cdb222951f61ffdfe148a60ed5730`|
|[local/blocks.json](local/blocks.json)|`ef594f797fd4f9f013280df8793e16a9970289ca21ad2a92f4b36f1911dffbdb`|
|[cloud/out/blocks.json](cloud/out/blocks.json)|`296e649714fbd398fbd411135460a4aae7acfacfd0b94373515afdee9ad2d38b`|
|[local/spot.json](local/spot.json)|`4412389dcd8316024f0942f4abf4893b94168c6fde152cb945734ba508d2d471`|
|[local/terminal.z](local/terminal.z)|`98cec0d52c3f0e1c33ac3747e09af47551d2233a57d91847b2ea4e9a282e9b51`|
|[score/tests.json](score/tests.json)|`1a17397afe632d20cd5cc8e2008acc37c90c3f37994bfb0163cf1cd068acbea4`|
|[score/gates.csv](score/gates.csv)|`a6a0a59024445eafda5a0c1f060402da08d97b06765154202b1853b697a9a6e6`|
|[score/graduation.json](score/graduation.json)|`6abd68ed0979dbca7c2519b54fcfbe6685e1d0ae197068d4bcadb243d8c8e0d3`|
|[logs/handoff.sha256](logs/handoff.sha256)|`9c05cbe9b876e81919d3ae937b05b0aebd8f931cc1596141e6a76b7dd7207cbb`|
