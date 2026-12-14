# D134 · 如何从冻结字节核到结论

仅有一次正式开封。以下核查都使用原输入或原记录。没有任何一条指令会创建、重启、释放远端会话。推荐先用已有证据复算，所有输出写到新目录。原档严禁原位运行会写缓存或覆盖结果的命令。

## 1. 最小复核

便携包与全档都可用。标准命令面向 Linux 小端主机、Python 3.10+ 标准库和支持 C++17 的 g++。进入解压后的根目录。先执行下列命令，第三行的文件只存在于整合的便携包。

```sh
export PYTHONDONTWRITEBYTECODE=1
sha256sum -c --quiet SHA256SUMS
python3 -I -S -B review134.py
```

整合脚本核对事前文件指纹、D133 程序表到观察器 DNA 的一一对应、双卡分片收据的有序 SHA256、实际批界与各面板总量。然后从显微镜内嵌的 37 条生命重新计算每拍收支与图规模、两臂共同前缀，重放 16 份主组程序，验证 480 个簇差、换号计数与重抽样下界。主表 [tests.json](score/tests.json) 的 `clusters` 是 16 个分子，公分母是 `scale`。必要分母缺失时，`observed=false` 和 `clusters` 中的 null 优先，`raw` 全零仅用于固定长度的算术校验。

另有 [文稿校对脚本](analysis_tools/copycheck134.py) 从封存 CSV 和分叉地址逐行核对主比较、分层实收、同史切除、结构、通信和预演的表格，含符号及取整。[核对清单](copy_check.json) 记录所查文稿和来源摘要。此检查不替代原始轨迹核对，也不校验表外所有文字。

只做两个分任务时可分别解出 [复算包](quick.zip) 和 [冻结观察器](prior/meta_genome_v5_observer.zip) 到空目录，命令如下。

```sh
t=$(mktemp -d)
unzip -q quick.zip -d "$t/read"
unzip -q prior/meta_genome_v5_observer.zip -d "$t/observer"
(cd "$t/read" && sha256sum -c --quiet SHA256SUMS && python3 -I -S -B quick134.py)
python3 -I -S -B analysis_tools/port134.py "$t/observer" scope/witness
python3 -I -S -B "$t/observer/mg5_shadow.py" --seed 0 --trace scope/witness/seed00.bmg5 --out "$t/seen.bin" --graph "$t/edges.jsonl"
```

复核载荷时，在解压后的便携包根目录运行 `python3 -I -S -B analysis_tools/readbyte134.py .` 即可从离线页面独立计算 527,462 对的 256 码响应统计。执行 `python3 -I -S -B analysis_tools/specimen134.py . my_samples` 还可以只凭冻结程序和三个感官文件恢复当时的个体，逐一核对这三例的 774 个局部替换结果。该程序依赖 Linux 兼容共享库和 g++。输出的 `.bin` 可载入显微镜，定位办法见 [三个示例](bridge/REPORT.md)。

若本机有 GCC 与消毒器运行库，还可执行 `python3 -I -S -B analysis_tools/standalone134.py .`，仅编译观察器的 C++17 部分，直接对照 16 个样本的输出与终值。

观察器读取真实感官收据，不能看到自己应选的动作。它把 12 个环境审计字段置零，对其余 84 字段与全部 2,528 B 再输出。直接在 [显微镜](MICROSCOPE.html) 里载入 `seen.bin` 可逐拍查看。因没有世界真值，本地载入时隐藏机关栏。不能把接触回放用于解释已经改变动作的长期后果。显微镜中的正式分叉含实际重新结算的环境、其余五人的自然响应。

## 2. 当地设备、跨机及回读三条证据

原登记和实施细则见 [HOLDOUT.md](HOLDOUT.md) 和 [PHYSICS.md](PHYSICS.md)。[文件清单](design/preopen.sha256) 覆盖 64 份开封前源码、物理细则、输入和分工，SHA256 为 `2cdabf9bef01cab1c3901bc754709e0d390a0927524777efc38aeaf17525ace5`。程序纯字节摘要不含 NPY 头，与文件摘要分别保存。时间戳来自本机记录，SHA256 用于完整性，未做外部公证。

- 每端都完整跑 4 片。每片连续 4 簇，7 个面板，共 992 批。`src/terminal134.py` 分别调用 CUDA 和独立标量 C++17 身体、地形与结算，原位比对 64 个寿终字段、96 个逐拍字段和完整池。`src/field134.py` 另查感官重放、图谱、收费、地形和出生身份。D133 冻结后首次实现 D134 地形，正式运行前只对 820 / 830 百万起的合成测试体调试。
- 单机每簇每面板 192 个世界，共 19 个独立或切除角色。六人每簇每面板 24 个世界，各赛 6 轮，含原场与 9 种分叉。每轮主组在物理座 r，其他人以相同偏移依次轮转。六人 6 个原场角色中每一位只计一次，9 次分叉只干预主角，五个对手也均保存。两种赛制 3 个面板的顺序均为 ABA、ABABABA、ABC。另有 3,072 个转安逸世界，各 6 种条件。
- 两地在内存中对当地独立标量做完整字节比较。跨机以 4 MiB 有序分块哈希比较，纳入数据类型与形状。`rtxJ/blocks.jsonl` 与 `cloudJ/out/blocks.jsonl` 分别来自本机与 A100。每行包含寿终、收据、私有态和 5 类额外读数的摘要。直接比较跨机有序清单，[分工表](dispatch/plan.json) 的计数只算一次。
- 切除分叉前，所有同场者的收据和整池都必须完全相同。`stop` 之前只有一趟，其他非安逸分叉在首次切换前。`unsynapse` 停直接传递、信用回写、载荷续传和突触响应学习，仍匹配、共激活、计费及允许付费预演。`scramble_tags` 仅错位用于匹配的配体。`lone` 仍付全部租金。安逸各配对分支取前 64 趟。事件收据保留当时物理位置、库存、动作和标签。死亡后无动作，收据归零，池按死亡时冻结。
- 在四个分片的跨机汇总以前，5080 全部输出已经设成只读，清点 4,372 个文件与 372 个轨迹卷。完整性依据见 [当时的目录清单](logs/local_before_read.sha256) 与 [时间和摘要](logs/local_before_read.lock)。便携包只能核对保留的摘要文件，全档能复核每一卷。
- 本机压缩收据全存于 `rtxJ/tapes/面板-条件.mg5`，严格不把生涯尾部截掉。`analysis_tools/tape5.py` 的 `Log(...).get(片内对局行号,物理座)` 返回整条生命的两个数组，顺序为时间、字段或时间、字节。片内行号为 `(片内簇序 × 每簇世界数 + 世界序号) × 座位数 + 轮换号`。字段及物理布局见 `src/format.h` 和 [身体说明](analysis_tools/TISSUE.md)。单机 `tuned` 直接取其卷，六人原场所有人同在 `main` 卷内。
- `src/retape134.py` 完整解出逐生事件和全池，再逐批哈希，按 32 拍独立复算趟级、分叉和财政读数。`quick.zip` 内的 `births.i32.gz` 来自这次回读，记录表头与批序在包内。便携档只含原始分块哈希、逐生摘要、精选完整病例和分析表，不能自行宣称又执行了全量 GPU 物理验算。

## 3. 持有完整档时的只读命令

在档案根目录执行。需要 Linux 小端、Python 3.12、NumPy、zstandard、带 OpenMP 的 g++ 与足量临时空间。浏览器测试另用 Playwright 与 Chromium。不重跑环境也能核对以下链条。

```sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30
export OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
w=$(mktemp -d)
sha256sum -c --quiet --strict design/preopen.sha256
sha256sum -c --quiet --strict logs/local_before_read.sha256
python3 src/check134.py . prepare
for j in 0 1 2 3
do
    python3 src/check134.py . "$j" "$w/cross$j.json"
    cmp "cross$j.json" "$w/cross$j.json"
    python3 src/retape134.py . "$j" "$w/retape$j"
done
python3 src/score134.py . "$w/score"
cmp score/tests.json "$w/score/tests.json"
python3 src/pocket134.py . "$w/score" "$w/quick"
python3 analysis_tools/ledger134.py . "$w/ledger"
python3 -I -S -B analysis_tools/margins134.py . "$w/margins"
python3 analysis_tools/timeline134.py . "$w/ledger" "$w/chronology"
python3 analysis_tools/routes134.py . "$w/routes"
python3 analysis_tools/recognition134.py . "$w/ledger" "$w/recognition"
python3 analysis_tools/preview134.py . "$w/ledger" "$w/preview"
python3 analysis_tools/pause134.py . "$w/preview" "$w/pauses"
python3 analysis_tools/choice134.py "$w/preview" "$w/pauses" "$w/CHOICE.html"
python3 analysis_tools/test_choice134.py "$w/preview" "$w/pauses" "$w/CHOICE.html" "$w/checked_choice"
python3 analysis_tools/transfer134.py . "$w/assay"
python3 analysis_tools/payload134.py "$w/assay" "$w/view"
python3 analysis_tools/scope134.py . "$w/scope" "$w/MICROSCOPE.html"
python3 analysis_tools/test_identity134.py "$w/MICROSCOPE.html" "$w/identity.json"
python3 analysis_tools/page134.py . "$w/ledger" "$w/chronology" "$w/view" "$w/routes" "$w/recognition" "$w/EVIDENCE.html"
```

其中 `margins134.py` 使用封存的 ledger 表，`pocket134.py` 和 `timeline134.py` 从原档的 `retapeJ` 读入。时间、系统版本、压缩库和临时文件名可以影响容器字节或耗时，应比较数组、逐生摘要和统计。`transfer134.py` 只在固定出手点做 258 种局部输入替换的双实现核对，不推进环境。显微镜生成脚本还会调用独立观察器核对已存的个人接触。上述分析指令均不推进地形。

原执行记录中，本机 30 线程在每个新建 `rtxJ` 目的地调用 `python -u src/terminal134.py . dispatch/chunkJ.json rtxJ store`。A100 通过既有 `with-gpu` 会话执行相同任务的 `digest` 模式，12 线程，返回有序对账和设备信息。[开封原则](design/OPENING.md) 禁止将重演用作再次选型。归档的机器专用交付脚本只作留痕，便携核验全程不使用它。

## 4. 查数索引

| 文件 | 单位与口径 |
|---|---|
| [16 簇](score/coupled.csv) · [判定](score/verdict.json) | 仅这 30 项计算全家族门禁。p_ge 记包含相等的尾部计数。 |
| [个体汇总](ledger/individual_clusters.csv) · [各场](ledger/combined.csv) | 同一面板、角色和创始簇，或三面板合计。原始费用为 1/240 卡刻度，总数不除以幸存数。 |
| [差额](ledger/delta.csv) · [竞争](ledger/redistribution.csv) | 每生卡或每场平均合计卡。前者用主组减对照，费用已取负。bonus 是名义盘面，no_food 扣掉落后及同拍分摊，不能与实收再相加。unpaid 是负净额截零的记账调整，没有实际返还。 |
| [层数](ledger/depth.csv) · [分期](ledger/phase.csv) | 首次出手含静止，只有触盘资格算合格。first_would 仅去掉当拍直接调制，first_noplan 仅去掉预演修正。切换前后汇总按真实趟数，和登记的簇与面板等权首试率区分。 |
| [趟序](chronology/timeline.csv) · [切换](chronology/switch.csv) · [等待](chronology/waiting.csv) | 原始计数，数组下标从零开始。earnings 为净热量刻度，would_R 为假设此趟终结时的逐生截零和，不参与选拔。等待量在 24 趟截断，未中者计 24。 |
| [相反答案](routes/first.csv) · [按簇](routes/founders.csv) | 每层第一次实际尝试。cue 与 lever 两组各自不放回。末层排除缺栓的配对候选，保留全部首试分母。详见 [事后读数](addenda/ROUTES.md)。 |
| [占用](ledger/occupancy.csv) · [生存](score/turn.csv) | 相同配对存活集的前 16、末 32 趟和真实主动回收量。结构单独列 40 B 本体、10 B 实存边，不能充当实际分配的显存。 |
| [字节配对](bridge/view/totals.csv) · [逐簇](bridge/view/cluster.csv) | 仅限指定的首次接通出手。以对为单位的描述，不代表整生因果差异。 |
| [每次发放按簇汇总](recognition/observations.csv) · [分叉后第一次错标](recognition/timeline.csv) | 前者按已有边的命中、付费成键、接收和错位情况计数。后者中 alter、pool、motor、first_net 是从出生起数的零基时点，−1 为整生未发生。配对详见 [口径](addenda/TAG_READOUT.md)。 |
| [分层实收](margins/channels.csv) · [等权首试率](margins/first_equal.csv) | 对照差按所有出生，前四层丰盘与末层丰盘分开列。首试率逐簇逐面板先取比，三面板和 16 簇等权。if_tried 的分母限于有实际出手，不能替代 hits。 |
| [预演分歧](preview/first.csv) · [分段汇总](preview/panels.csv) | [事后分析](addenda/PREVIEW_READOUT.md)。只用已存票据，比较 main 与 bill 的首次动作差异，另列各阶段实际改选去向和旧后继保留。 |
| [静止与撞墙](pauses/scenes.csv) · [交互分歧](preview/CHOICE.html) | [事后补充分解](addenda/PAUSE_READOUT.md)。逐事件复查因预演转向静止时的负值后继，分开记录同一入口走过丰路或死胡同的历史。 |

## 5. 从零复算亲本与网格

[选育溯源](origins/README.md) 单独以原档案清单为准。若持有全档，可在另一个空目录解出 `origins/SELECTION.zip`。要复核 D132 的代际选择与 D133 手工排名，运行下列第一行。进一步重建每代 DNA 时运行第二行。全程使用原盈余列，未采用 D134 任何结果。

```sh
python3 -I -S -B selection134.py
python3 -I -B selection134.py --dna
```

若只有终验便携包，里面提供了选育脚本、固定程序以及 [已验结果](origins/dna.json)，庞大的每代选择文件另在 SELECTION.zip。两包的 `programs` 摘要均指不含 NPY 头的 61,440 B。两份二进制包各自独立，选育复核不需要终验包。禁止据终验修改候选或另开正式世界。
