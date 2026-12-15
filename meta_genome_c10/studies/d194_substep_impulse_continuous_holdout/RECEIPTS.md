# D194 运行凭据

## 时间与隔离

D193 完成程序、权限、DNA 和独立观察器的只读冻结后，D194 在 2026-12-15T07:38:34,371395980+00:00 [登记输入](logs/unlock.txt)。后续建立终验地形。[地形自检](logs/geometry.txt)、[清单](logs/register.sha256)与[设计](design.json)均在唯一一次主跑前完成。[终验锁](logs/final.lock)的时间为 2026-12-15T07:42:17,879917661+00:00。时间为两台主机的 UTC 时钟，未使用外部公证服务。

|端点|主跑簇|开始 UTC|主跑秒|样本与核验秒|编译|
|---|---|---|---:|---:|---|
|rtx|0–9|2026-12-15T07:43:49.000+00:00|20.126|307.795|[6/6 零栈与零 spill](local/build_gpu.log)|
|a100|0、10–15|2026-12-15T07:43:49.000+00:00|27.624|517.542|[6/6 零栈与零 spill](cloud/out/build_gpu.log)|

两主分片使用同一计时屏障。[轻量连接检查](logs/link.log)确认既有 bm-cell-a100 会话、设备和空闲状态。两个计分流程实际起点相差 0.000006 秒，主计分重叠 20.126 秒，抽检重叠 300.297 秒。按各自系统时钟估算，区间含主机侧的处理和哈希时间，不能解释为纯内核占用时间。见[时间复算](logs/timing.json)、[本机日志](logs/run.log)、[远端日志](cloud/out/worker.log)与[单次传输记录](logs/colab.log)。双方各执行一次登记主跑，簇 0 只计一次，其余复演只核对原输入。

## 证据覆盖

- [盲审计数](audit.json)覆盖 7,152 个未见世界、827,712 条席位生命、3,140,935,851 步实际出力，包含竞争者和同史分叉。整簇 0 七个面板各座位的终身账目逐字段互核。全部 112 个分层样本块各自按八个时间片对齐摘要。
- RTX 5080 与本机 30 线程 C++17 在内存对照 144 个当拍字段及 2044 字节全池，A100 对同一批次给出相同字节流的分块 SHA256。初检真实动作 77,415,487，顺序补足后共 77,415,487，差异 0。休息、死亡、补齐位置均不充当真实出力。共同前史 31,059,072 席位拍逐位相同。[补块记录](supplement.json)。
- [冻结观察器](logs/shadow.json)重放 128 条实流，共 1,002,496 个时钟位置，差异 0。另在临时构建中删除模拟器私有字段名与调度入口并改用快速控制器，检查重放不依赖它们，见[遮蔽对照](logs/boundary.json)。
- [原始账本复算](logs/raw.txt)、[门禁合取复算](logs/conjunction.json)、[接触总数](logs/pressure.json)与[边界样本](logs/gate_edge.csv)保留全精度输入。抽检范围外未逐拍导出大体积快照。重放只核验原有计分世界，无追加科学样本。

### 离线记账校正

c9 的单步审计将所有非错岔伤害与当前仍贴墙的受伤数相等。本轮的最后子步可以已经脱离，沿用该等式会报警。计分后仅更正离线核算，冻结的模拟器、核函数、输入、死亡和结算、分母及门禁均未改动。全席位换律后的 51,754,692 次扣血分成 8,879,553 次错岔、41,712,523 次末子步仍有壁面接触的机械伤、1,162,616 次末子步没有壁面接触的机械伤。是否仍贴墙与是否有皮肤读数是两个量。独立按冲击和纯超压拆分共 2,475,813 与 40,399,326 次，抽检逐拍复核三个子步合账的最大值及末壁标志。另按增加 no_impulse 后的登记臂数重算席位数与 76 × 16 个簇差槽位。

## 上游与离线核验

[前序清单摘要](logs/predecessors.sha256)链到 D191–D193。开炉与收尾的[上游指纹](logs/upstream.after.json)一致。公开仓固定在 `efa0d327bae90897e8d0611a8d7aec37dc1eed89`。D1–D190 与 cmg1–cmg9 共 199 个上游目录，核对顶层权限和 198 份清单自身摘要。缺少清单时只核对顶层权限。三维目录、交接与总纲等 691 个文件逐一核对摘要，另逐条校验 7D-1、7D-2、7D-3 原 SHA256SUMS 的 102、231、298 项。云端会话状态见[收尾记录](logs/session_final.txt)。传输重试见[时间复算](logs/timing.json)，从未据结果重抽种子。

仓库根目录执行 `python -B fast_track/embodied_cell_evolution/development/cmg10/recheck_c10.py --readonly --full`。需要 Python、NumPy、C++17、OpenMP 和 sanitizer，复核写入临时目录，不需要 CUDA 设备或 Colab。核验涵盖已存证的三端结果、遗传归属、抽样标量重演和统计重建，不能从结果文件证明采样范围外的一切中间计算。科学阴性不会使工程命令报错。

|文件|SHA256|
|---|---|
|[inputs/FROZEN.json](inputs/FROZEN.json)|`9dcfcad3b185ad09d1c195743c9651e4af8fe28b876319a131949384d325c4f8`|
|[inputs/c10.i8](inputs/c10.i8)|`14272b0cd3c86c4527408429e90f1b0a2841e2e0a0c373a022a7612b96f568a2`|
|[design.json](design.json)|`0b30696493e32c490462bceb11a840378293c6d4e0d6b6cf44b4106545571b8b`|
|[logs/register.sha256](logs/register.sha256)|`20f63607f8cc38f99f752d8af8470fb8e9f08d51457b12c15beec90eb8db25cb`|
|[logs/upstream.after.json](logs/upstream.after.json)|`d83e9ed0ddc2ae0db86b789c07c0ef021c51f7decb015ec2edddf3419432a579`|
|[local/blocks.json](local/blocks.json)|`a476a905e539eee03ad7a5810a99b9394431a08700a6383a8e2b14cf1c76b0b2`|
|[cloud/out/blocks.json](cloud/out/blocks.json)|`815edba6270e75856c26f716375117d5a656d0ac12b2f078344a0652362e767a`|
|[local/spot.json](local/spot.json)|`9450256400b572ee6cca76c85ccf616244a5807252b3a3b6967254e640209c37`|
|[local/terminal.z](local/terminal.z)|`8d72bdf88e08d8ff05b87c359b99b6e20145936edb8c0808b406fdd96ab6eccd`|
|[score/tests.json](score/tests.json)|`1d3243cd069a4091c08eebe08338557e53993eb35af3c285b9740a165756adff`|
|[score/gates.csv](score/gates.csv)|`65cde5767b67deb3c0a4a99fa83fa7700eb28a87ec8e06c9e2d18988aa15498d`|
|[score/graduation.json](score/graduation.json)|`62b4ca4ea6cf370ddb0e7e0523271f17db2f0a95537336ae8fe43bb209c666a7`|
|[logs/handoff.sha256](logs/handoff.sha256)|`d3455ca7daeba9cb07f80c8164239c81ab5b9dad0312a379f7d06ac47552415c`|
