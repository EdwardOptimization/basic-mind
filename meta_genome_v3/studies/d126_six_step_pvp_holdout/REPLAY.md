# D126 证据与复核

[最初登记](HOLDOUT.md) · [细则](DESIGN.md) · [冻结清单](protocol.sha256) · [执行代码](src/exam.py) · [选择了哪些基因](validation/strides.log)

## 只读重算

归档在生成整包 SHA256SUMS 后去掉全部写权限。设 `$ROOT` 为该目录绝对路径，`$WORK` 为本机一处新的可写空目录。读取所有校验数据和压缩收据约需数 GB 磁盘读取。使用本机小端整数、Python 3.12、NumPy 2、zstandard 及支持 OpenMP 的 g++。本段不需要 GPU、网络或 Colab。

```bash
cd "$ROOT"
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet SHA256SUMS
python -B -u src/review126.py "$ROOT" "$WORK/certification"
cmp certification/tests.csv "$WORK/certification/tests.csv"
cmp certification/contrasts.csv "$WORK/certification/contrasts.csv"
cmp certification/verdict.json "$WORK/certification/verdict.json"
python -B -u audit/scope126.py "$ROOT" "$WORK/analysis"
```

程序验证两次运行的输入、两卡输出及分块承诺，在临时目录编译不含控制器的[独立收据解码](src/receipts126.cc)。从 8 B 记录重建实际支出、逐生盈余、伤害、接触、死亡、零动作、配对存活后的字节和结构成本。独立聚合 17 组整数差向量，再与 48 字事件导出的原始窗口交叉核对。最后做两种符号枚举和相同随机流的两种配对重抽实现。直接重算可以核对原始输入和配对结论。要复现每个未保留完整 48 字样例的内部中间量，须重新执行当初完全相同的冻结模拟器。

## 证据如何排列

- [公开布局](inputs/schema.json)列出顺序。每个 `inputs/pK.npy` 是世界 × 出生列 × 12 个 uint32。前八项为世界键、面板、尝试数、噪声、坏位、预留零、平局流和首次边界。最后四项为程序、切除码、安逸开关和物理座位。世界与各次边界另有 ids、edges 文件。每段世界连续均分为 16 个创始簇。基因表槽宽 304 B 仅为传输步幅，程序分别取前 284、304、200 B。尾部填零且不传入身体。校验需按有效宽度比对原观察器，整行哈希含填充，两种指纹分别列出。
- 单机第 0–9 列按 roles 所列十个角色排列，第 10–13 列为 v3 禁预演、禁分支、禁凋亡、照付查询费但禁修正。安逸三列分别为 v3、禁凋亡、保持原支付。PVP 列下标为 `18 × 轮换 + 6 × 阵容 + 座位`，阵容 0 完整体、1 仅禁止其中的 v3 预演、2 仅禁止其中的 v3 分支。还原角色为 `(座位−轮换) mod 6`。同一世界的六轮归属同一簇。
- 以 0 起计的 K 表示面板，FF 为两位创始簇编号。`rtx/pK_FF.npz` 和 `a100/out/pK_FF.npz` 各含 5 个数组。sha 的四维依次为批次、来源、每 32 人一组、SHA256 的 32 字节。六个来源依次是座表、逐生 48 项、逐拍 48 字、分叉快照、18 窗口 × 80 项和逐拍 8 B 收据。先检查各自 GPU 与独立标量完整原始内存，再比较两卡全部摘要、逐列窗口总和 sums、第一世界第一轮的终值 ending、快照 check 和开头、边界前、边界后、末尾各 36 拍 selection。跨卡比较以原始块哈希为据，未把 700 多 GB 内存从云端搬回。
- `rtx/raw/pK_FF.npz` 中 states 为每个人 968 B，头四字节到达标志，后续是第一次边界扣款前原始身体。v3 和 v2 各 964 B，D118 为 604 B 与外接能量 4 B，再补零到 964 B。边界前已死者为全零。records 为世界 × 出生列 × 18 个窗口 × 80 个 int32。窗口依次为全程、首界前、首界后、界前 128 次、末 256 次、0–6 各段及第 1–6 段开头 32 次尝试。全程前 48 项等于逐生统计。局部窗口第 0 项改记窗口内能量变化，第 27 项表示进入，第 1、28 项不填。窗口不产生新的 R。每个窗口计费分母以实际有账单的拍数为准。
- `rtx/raw/pK_FF_trace.npz` 保留每簇第一世界全长 48 字。单机及安逸全列，PVP 保留第一轮全部三个阵容。死后为全零，最后一次扣款致死的一拍仍有账单。字段 0–38 由 [account.h](src/account.h) 的 post 与 [records.h](src/records.h) 的 log 分别写入，39–43 为已出手才写的尝试、阶段、动作前姿态与栓、动作后姿态与栓、双动作非零/局部正确/受伤/合格请求。44–47 保留零。物理日志和所有窗口统计只能事后读取。

### 每一拍的 8 字节

`rtx/raw/pK_FF_SSS.ticks.zst` 以簇内起始世界 SSS 分块。按连续世界、出生列、时间、两个小端 uint32 存放，批大小 128/16/256 分别对应单机、PVP 和安逸场。两字同时为 0 表示生命已终止之后的空白。位号从最低位 0 开始。所有参与打分的量都可以从这套记录和原有座表复算。

| 字 | 位 | 含义 |
|---|---|---|
| 0 | 0–2、3–5 | 实际动作加一，0 表示未运动。下一项为预演前首选 |
| 0 | 6–8 | 实收索引，依次对应 0、20、32、48、72、−48、−192 |
| 0 | 9、10、11–16 | 可领食物、局部正确、内部父地址 |
| 0 | 17–18、19–21 | 本拍扣费查询数、死亡阶段 |
| 0 | 22–27 | 建槽、换出、主动回收、唤醒、任何休眠、同址分支 |
| 0 | 28–29、30、31 | 结算后栓、执行预演、发生改选 |
| 1 | 0–8、9–13、14–18、19–23 | 计费前堆字节、活跃子槽、休眠子槽、父槽 |
| 1 | 24–25、26–27 | 新增父槽、运动费代码 0/1/2 对应 0/24/80 |
| 1 | 28–29、30、31 | v3 首选后继置信度、任一非零修正、任一票据有非零整数权重变化 |

第一动作反馈统一零，第二动作实得零照常结算。死亡码 1–5 依次对应生命与维护、建设、查询、运动、损伤。预演费阶段致死时已有扣款但未完成查表。运动费致死时可能已完成改选，未执行动作。历史 v2 的查询与否决字段保留旧语义，不用 v3 的置信度解释。

## 复现实验的命令记录

复现需要两个独立的空输出目录。以下命令只适用于另行授权的完整复查，不能写回原目录。环境变量和只读核验相同。需要本地 CUDA、远端同架构编译环境和已经授权的 GPU 包装器。计算量为两卡各自完整执行全部 112 个组合。脚本不负责申请、重启、释放会话或管理守护进程。

```bash
cd "$WORK"
cp -r "$ROOT"/{src,inputs,local.json,cloud.json} .
mkdir rtx
python -B -u src/exam.py . local.json rtx
"$WG" bash src/ship_parts.sh src cloud.json a100 "$PWD/inputs"
```

实际两条执行链同时开始，次序相反。完整的 `review126.py` 还会读取原 protocol.sha256 及其全部登记文件。单独重演可直接对照各 pK_FF.npz 解压后的数组，压缩容器的时间戳和设备计时不参加比较。需要从上一阶段重制输入时，在新目录准备 src、空 inputs 和 design.sha256 中的文件，用 `python -B src/prepare126.py . "$D115" "$D118" "$D121" "$D122" "$D123" "$D124" "$D125"`。它不运行任何个体。

### 开考前纠错

第一次合成检查发现通用记账器清零了新增的物理观察字段，见[日志](validation/first/first.log)。改为先完成通用记账再写观察字段。D118 旧入口为非零反馈而设计，局部副本只删去两处禁止零收据的断言，见[差异](validation/zero.diff)。另在人工校对时发现 304 B 带填充哈希与 284 B 裸字节哈希不可直接比较，按各自宽度全部核实，未修改基因。开考前重编译的[最终合成测试](validation/complete.log)、[物理枚举](validation/physics.log)和[标量消毒检查](validation/sanitized.log)均通过。

## 从已存记录读出行为

先完成只读重算中的命令。下面以同一 `$WORK` 为例，另外需要保持原相对位置的 D124、D125。观察器用 D125 原程序对照已经发生的接触，拒绝提案与实行动作不一致的历史，不执行物理查询，不估计其他行动的收益。

```bash
cd "$ROOT"
python -B -u audit/passage126.py "$ROOT" "$WORK/analysis/passage.csv"
python -B -u audit/test_reader126.py
python -B -u audit/reader126.py "$ROOT" ../development_d125_20261213_v3 ../development_d124_20261213_v3 "$WORK/readings"
python -B audit/tables126.py "$ROOT" "$WORK/TABLES.md"
cmp analysis/TABLES.md "$WORK/TABLES.md"
python -B audit/dashboard126.py "$ROOT" "$WORK/first.html"
python -B audit/publish126.py "$WORK/first.html" "$WORK/EVIDENCE.html"
for f in analysis/*.csv readings/*.csv EVIDENCE.html; do cmp "$f" "$WORK/$f"; done
```

生成独立交互页时，dashboard126.py 从首个位置参数读取 certification 和 analysis。上面示例从原归档构建，表格另已独立比较。页面不发出网络请求，指向报告和表格的相对链接只在同目录结构下有效。另可用装有 Chromium 的 Python Playwright 执行 `python -B audit/web126.py "$WORK/EVIDENCE.html" "$WORK/screens"` 复查大屏、小屏、全部 16 个创始簇及 7 个指标的显示。

### 如何看解释性表

[分析范围](audit/SCOPE.md)、[观察器核对](audit/READER.md)和[阶段读数](audit/PASSAGE.md)写于正式执行开始后、合并读分前。它们仅用于解释，不参与主判据。[程序指纹](offline.sha256)与[正式协议](protocol.sha256)分开。所有 CSV 编号从 0 起，阶段 index 是发生第几次切换，从 1 起。

- [窗口](analysis/windows.csv)按面板、创始簇、角色和窗口给出原始合计。R、net、rectification、food、injury、base、motion、upkeep、build、think 的单位为刻度，claim、denied、amount0–2 为整单位。全程 net 为末额减初额，rectification 为 R 与它的差。仅全程定义 R，窗口用净流量。n 固定为出生数，entered 为有扣费拍的生命数，exposed 为有实际出手的生命数，any_ 前缀为至少发生一次的人数。窗口缺行说明该组无人再到达，或无此阶段。idle 数真实 0 动作，lead_zero 数有真实出手的预演前首选 0。zero 沿用旧名字，在 v3 中指首拍零即时回报后的后继记录更新，不能用于退避率。
- [抢食](analysis/market.csv)从压缩事件重建全部物理座位。food_contested、food_unique_with_peers、food_alone 的单位为实得整食物。分别有多个有效请求、有其他人出手但仅自己请求、只有自己出手。planned、changed、backed 和 adjustment 仅对实际出手计数。v3 中 backed 须与 planned 一致，非零修正不一定触发改选。抢空且有父或子估值发生整数变化计作 changed_on_loss，无法涵盖其余状态。
- [对手账单](analysis/comparison.csv)与[分叉](analysis/forks.csv)均记差额，以 v3 减对手或完整体减干预。difference、claim、denied、injury、basal、rent、build、think、motion、floor 为有符号刻度合计。完整体少受伤、少短付或少缴费记正，floor 为截断调整差，后九项相加还原差额。changed_common 数首次动作分歧时两侧都出手的配对，changed_length 数仅一侧仍能出手的配对。只有 PVP 中 v3 改程序，其他角色的差异反映对手反应。复杂延续与安逸从同一前史改变支付，属于环境对照。
- [安逸配对](analysis/paired.csv)只取双方同活者。bytes、alive_units、dormant、parents 均是按拍累加。rent 与 build 为刻度。正式统计先在每簇算出末 256 次配对均值再等权，上方交互控件及部分描述性表会按所有配对实际拍数汇总。请勿将凋亡、满堆替换和卸掉 6 B 支架相加。
- [切换早窗](analysis/passage.csv)按原窗口的 32 次尝试统计。entry、closing 和 paid 分别为入口合格、末段合格、末段实收。any_ 为已达成人数，first_ 为这些人第一次到达的尝试序号之和，仅在分母非零时除以相应人数。all 包括所有出生，alive 只取该角色活到最终的身体。阶段分母差异可能非常大。
- [接口](readings/replay.csv)每行是一条实存历史中的主组样例。snapshot 为首界时仍活着且 964 B 一致。death 取最终死亡码，0 表示存活。[首槽](readings/admission.csv)的 excluded 指在实际局部历史上将距离放宽后仍无正票者，unresolved 是放宽后有正票但没建槽者，opened 是实建过子槽者。三者互斥。first_world_exact 使用首个样例的原始触觉重算距离。sign_ceiling 引自 D124 的[反馈递推](../development_d124_20261213_v3/diagnostics/feedback.csv)，放宽所有可遇能量但固定第一拍真实能量和距离。二者放宽方式不同。首槽检查不适用于已建槽又回收后的再次生长。

检查脚本均拒绝将结果写回现有目标。演示的合成测试只核对算术与布局。首轮自测曾把同一世界的另外两臂当成三个世界，已更正为三个独立数组位置，[160 条人工票据核对](logs/dummyreader.log)通过。没有对计分程序作任何改动。

## 读分后两项补充分解

两个问题分别写入[存活和槽位的范围](AFTER_OPENING.md)与[旧路的范围](ROUTES.md)。都只读同一套记录。它们没有写回登记、控制器、环境、分叉或主判分。按上文复算出 analysis 和 readings 后可加做以下检查。

```bash
cd "$ROOT"
python -B -u audit/aftermath126.py "$ROOT" "$WORK/decomposition"
python -B -u audit/routes126.py "$ROOT" "$WORK/decomposition/routes.csv"
python -B audit/supplement126.py "$ROOT"
for f in decomposition/*.csv; do cmp "$f" "$WORK/$f"; done
```

- [存活分组](decomposition/partition.csv)中 n 为全组出生数，k 为该种结局的配对数。各结局的原始差为刻度，每行除以 64n 得对总差额的贡献。只在该结局内表示条件均值时除以 64k。不能把四行的 n 再相加。
- [共同出手](decomposition/overlap.csv)中 a 与 0 代表 v3，b 与 1 代表对应对手。together 是两边在同一个结算拍都完成运动，a_only/b_only 是仅有一方仍完成运动，场上还可能有其他人。visible0/1 是共同出手时各自合格申请数。shared_food0/1 与 extra_food0/1 是上述两种情况下两边实际领取的食物总单位。both_eligible 仅在 PVP 表示同场争夺，单机为各自单独世界的同拍统计。
- [槽位](decomposition/stock.csv)的 started、first 和 initial_eight 分别是曾建子槽、第一拍建、前八拍内建的生命数。first_removal_by_9/33/129 是到该计费拍为止已至少回收一次的生命数。retained_* 按存活快照，after_all_receipts 是账本建减换减回收，含死亡时尚未回收的槽。每拍校验槽数连续性，首界从身体原始偏移 720 B 读出数量，再和下一拍收据及前史净变化核对。
- [逐例](decomposition/instances.csv)列出首界后发生过预演、休眠、唤醒、跨支读取、兄弟生成或主动回收的原始主组。boundary 是边界前的拍数，first_build 与 first_prune 从 1 起，0 表示未发生。delta 为完整体减对应干预的刻度，different 比较真实动作及实收二元组，first 是首个分歧距边界的拍序。两种干预的动作与实收一致不表示它们全部内部状态相同。
- [旧路](decomposition/routes.csv)只读首界和后续各次切换的前 32 次尝试，仅计有实际入口出手的机会。opportunity 为实际次数，prior 与 initial 表示有上一阶段或出生第一阶段 A 的同室入口正食物收据。repeated_prior 与 repeated_initial 表示在对应子集中复用旧第一动作。qualified_initial 只计复用且当前申请合格。首界均与第一段 A 比，后续切换需区分两种参照。
- 第一版补充导出代码读取 NumPy 不连续高级索引时把角色轴放在了世界轴之前，[索引报错](supplement_precheck_1/decomposition.log)发生于首批，未写出任何表。改用指定轴的 take 后核对每批形状。另在 CSV 校验中按文本读取角色和存活分组，窗口表省略无人进段的行时要求早窗的进入、出手、实收计数均为零。最终[交叉核对](logs/supplement.log)与[新目录复算](logs/clean_extra.log)通过。

### 快照与链接

请从本层 [HOLDOUT.md](HOLDOUT.md) 和 [DESIGN.md](DESIGN.md) 阅读。两个文本在 src 及 a100/src 中有传输用的逐字节原件，当中的相对链接以阶段归档根目录为起点。[核心文件和旧清单校对](logs/consistency.log)包括 D123–D126 紧凑身体、标量解释器与本次 16 份主程序的观察器比对。

### 最终显示与文字校验

第一版的三位小数会把单机 308 次退避显示成 0.000%。[显示修正](audit/publish126.py)对小非零数保留 6 至 8 位小数，列出原始动作次数和分母，并列出单机、同场分别通过的对手数。原始页面由 dashboard126.py 生成，压缩副本为 [first-render.html.gz](logs/first-render.html.gz)。[两次发布检查](logs/format.log)确认嵌入的数据逐字节一致。[最终大屏和手机渲染](logs/finalweb.log)还可用 `python -B audit/precision126.py "$WORK/EVIDENCE.html"` 补查 320 至 1,200 像素宽的具体数字。

在归档根目录运行 `python -B audit/check_text126.py . ../../../../docs/META_GENOME_V3_HANDOFF.md` 可从已核验的逐簇文件检查正式报告、机制表和移交表的数字。该程序只解析表格并检查所显示小数位的舍入误差。另从项目根目录运行 `sha256sum -c results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/logs/deliverables.sha256` 可核对外部移交文件与工作区实现索引。
