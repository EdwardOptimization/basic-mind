# D138 · 按问题选择复核路径

核查前先从可信来源取得压缩包指纹，在只读证据外的新目录解压。证据包本身可以离线浏览。核验器会编译并运行包内 C++，应先确认来源。所有路径按 Linux 文件系统写。时间戳和内容指纹用于检查一致性，未使用第三方时间戳服务。

整包内大文本使用 ZIP 方法 14（LZMA）。部分系统的 unzip 会跳过这些成员。下列命令使用带 lzma 的 Python 标准库完整解压到新目录。

```sh
work=$(mktemp -d)
python3 -I -B -S -m zipfile -e V6_REVIEW.zip "$work/review"
cd "$work/review"
python3 -I -B -S VERIFY.py
```

## 不需要显卡的三个入口

| 想核对什么 | 在相应解压目录内执行 | 核对范围 |
|---|---|---|
| 整个证据包 | `python3 -I -B -S VERIFY.py` | `V6_REVIEW.zip` 包含 D135–D137 报告引用的文件、D138 输入、传输、分片、逐生见证、表格、显微镜和代码快照。 |
| 从盈余到部署 | `python3 -I -B -S lineage138.py` | 单独的 `D136_D137_LINEAGE.zip` 从原始标量记录、整数伪随机地址与全部手工 DNA 重建排名、32,768 代内种群和最终的 160 份部署权重。 |
| 从逐生记录到 48 项判定 | `python3 -I -B -S proof138.py` | [D138_PRIMARY.zip](D138_PRIMARY.zip) 从 405,504 次出生、4,128,768 条涉及首试判据的逐趟记录及固定重抽下标复算判据。该包也放在整包的 D138 目录下。 |

需要小端主机、Python 3.10+、支持 C++17 的 g++。谱系重建用 128 位整数。用默认断言，勿加 `-O`。三条路径不依赖 NumPy、硬件服务或第三方 API。用户取得的包可包含不同证据层次，详见 [选育见证](audits/lineage.json) 与 [主检验见证](primary_audit.json)。核对程序的 `errors=0` 和登记的科学门禁通过数分别读取。任何一步报错均应保留原件并定位差异。

在整包的 D138 目录或本机 D138 原档可单独运行以下检查。

```sh
sha256sum --quiet -c design/preopen.sha256
python3 -I -B -S tools/receipts138.py .
python3 -I -B -S tools/bridge138.py .
python3 -I -B -S tools/isolation138.py .
python3 -I -B -S tools/complement138.py . verify | cmp - audits/complete.json
python3 -I -B -S tools/still_audit138.py .
python3 -I -B -S tools/spectra138.py .
python3 -I -B -S tools/posthoc138.py . | cmp - audits/posthoc.jsonl
python3 -I -B -S tools/edition/review138.py .
python3 -I -B -S tools/observe138.py .
python3 -I -B -S tools/interruption138.py .
python3 -I -B -S tools/lease138.py .
```

- [isolation138.py](tools/isolation138.py) 重建 [285,632 个世界编号与随机键](isolation/README.md)，核对 D136、D137 阵容与 D138 六人轮换，并报告可见编码的复用范围。
- [bridge138.py](tools/bridge138.py) 核对 [两次首试读数](reference/VIEW.md)。先与上游指纹核对三份 v5 只读材料，再从 D134 及 D138 的簇级记录对齐条件分母。没有运行旧地形或改动旧档。
- [receipts138.py](tools/receipts138.py) 用调度记录、原始请求、云端工作脚本、两端回执和轨迹清单核对 [8 份分片记录](audits/devices.csv)。完整上传和下载内容由下一步重开 tar 核对。已排除的 83 条中断文件与 936 条正式轨迹文件分列。
- [核对程序](tools/edition/review138.py) 核对 71 个开封前文件、补充清单、分片顺序和 SHA256、完整座次与部署、上游清单指纹、可携带复算包、8 份数字附表和两张交互页。从导出的记录重算 768 个创始簇差的 1,536 个左右项。关系图由模拟器之外的 C++ 代码核对。另有两处中断材料以便核对原件接续。
- [observe138.py](tools/observe138.py) 从 D137 冻结包独立提取观察器，逐份重放 [144 条传感流](stream/public.z)，输入只有自身已见信息。完整原始流的 [逐生清单](stream/index.jsonl) 有 12,672 条。观察器能复现动作、个人账单和全池，不重建机关地形或其他参与者的动作。12 个地形专属字段按约定在观察器输出中置零，实际值由双机物理路径核对。
- [interruption138.py](tools/interruption138.py) 复核未完成分片已写出的 222 条批记录、原压缩流指纹和原任务远端续读。中断前的 14 条流缺少结束索引，只把已有负载与最终流相同偏移的前缀进行比较。完整重叠字节和终验数组只在本机原档中保存。详情见 [执行收据](RECEIPTS.md)。
- [lease138.py](tools/lease138.py) 检查云端实例丢失后重发的编号 5，直接对比两次传输本地保留的完整压缩包、同一冻结请求和 38 项内容，核对只有一份结果进入交叉验证。
- 单独谱系包对 128 份原始标量谱系、16 份网格结果和既有 SHA 清单复算。输入是每程序合计盈余，不能单凭该包检验每一个训练个体的物理转移。第三方若需从零复演选育，应另取 D136 和 D137 整档，按阶段内 `REPLAY.md` 运行。

### 原始计分与表格导出的边界

登记的 [主计分脚本](analysis_tools/score138.py) 在完成 48 项计算、C++ 复核和 tests.json 写盘后，遇到缺分母的 paired 空值无法写入标量 CSV 列。首次的 [原始 JSON](recovery3/export1/tests.json)、[部分表](recovery3/export1/gates.csv)、[首轮日志](recovery3/export1/primary48.log) 与 [导出核对](audits/export.json) 均保留。下方 [导出器](tools/export138.py) 直接调用原脚本，在临时目录重现原异常并要求 JSON 和部分表分别逐字节相同，再呈现全部表格。缺失一律留空。该过程不涉及重跑环境。[标准库逐格复核](tools/read_csv138.py) 比较这三张表和第一份统计，另核对编号 7 的原包续传。

### 为什么离线包另有一份见证程序

第一版 [逐生复核器](tools/proof138.py) 最后额外检查了三种分叉的相反 b 配对。冻结的主表仅为主组输出该分母。保留原 [异常记录](recovery3/packet1/packOfficial.log)。[补充表](audits/supplement.json) 只能填充登记外的 576 个计数，不得覆盖主表项。[补表核验](tools/complement138.py) 从既有首发总表和逐趟记录分别核对这组计数和其余 14 份未变载荷。[修订后的逐生核验](tools/edition/proof138.py) 与 [整包核验](tools/edition/review138.py) 各保留一份 [逐生差异](tools/edition/proof138.py.diff) 与 [整包差异](tools/edition/review138.py.diff)。使用整包中指定的版本，勿混用旧核验器和新格式。主检验的 JSON、48 项、统计口径和输入没有改变，详见 [收据](RECEIPTS.md)。

[静止位置](stillness/README.md)和[表达分布](spectra/README.md)两项在读完成绩后进行。标准库核对逐簇计数是否与原账本一致，并从表格重建附文。只有含外盘逐拍原件的整档才可独立从 3,040 B 池重算这两项。

## 只读查看

直接打开 [EVIDENCE.html](EVIDENCE.html)。在“对手”部分先选场地和对手，然后查看共同出现的主组分母。网页给出计划趟、到达、双栓、实际首发与相反 b 的区别。点击样本进入 [MICROSCOPE.html](MICROSCOPE.html)，可沿同一趟查看提示离开、共同中继、末锁首发及分叉轨迹。显微镜含 6 组、22 个实例，按 [补充取样规则](addenda/READOUT.md) 选取。图中地址会复用，追踪身份还须检查出生拍。视觉例证不能替代全样本对照。

[事前登记](HOLDOUT.md) 与 [物理定义](PHYSICS.md) 约定目标和限制。[tests.json](score/tests.json) 给完整有理数、显著性和合取判据。[paired.csv](score/paired.csv) 的 `lhs` 和 `rhs` 为未做十亿分之一舍入的原值，`tested/scale` 为投入检验的差值。条件率缺失时保留缺失。每卡等于 240 刻度。寿终 R 取净盈余非负部，死亡不充值。[表一](tables/01_TESTS.md) 汇总全部判据，[表二](tables/02_COST.md) 完整拆账，[表三](tables/03_ROUTES.md) 按路径分母列明原始计数，[表四](tables/04_CARRIERS.md) 追踪特定载荷，[表五](tables/05_EXPRESSION.md) 看表型、工作与细胞身份，[表六](tables/06_CIRCUITS.md) 看寻址、付费改选和行为首次分歧，[表七](tables/07_RECYCLING.md) 看回收及其对照，[表八](tables/08_JOINT.md) 看两条线索的同拍读入。

## 本机整档复核

以下命令仅在包含全部原始目录的 D138 工作区原档可用。使用现有小端 Python 3.12 环境，含 NumPy、zstandard、g++、OpenMP。按存储和内存预算逐项执行，保持档案只读。下例不请求云端计算。

```sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export MG6_TAPES=/mnt/deepflow/basic_mind_v6_d138_20261214
archive=$PWD
work=$(mktemp -d)
sha256sum --quiet -c SHA256SUMS
cmp tapes.sha256 "$MG6_TAPES/SHA256SUMS"
(cd "$MG6_TAPES" && sha256sum --quiet -c SHA256SUMS)
python -B tools/check138.py . prepare
for piece in 0 1 2 3 4 5 6 7
do
    python -B tools/check138.py . "$piece" "$work/shard$piece.json"
    cmp "$work/shard$piece.json" "checks/shard$piece.json"
done
python -B tools/export138.py . "$work/scores"
for name in tests.json paired.csv gates.csv sequence.csv
do
    cmp "score/$name" "$work/scores/$name"
done
python3 -I -B -S tools/read_csv138.py . | cmp - audits/csv_check.json
python -B tools/tape6.py "$MG6_TAPES/rtx0/p_aba-main.mg6" 0 0 "$work/first.npz"
```

`*.mg6` 以每生每席为最小可解压单元。编号从 0 开始。每份记录含按时间排列的 128 个小端 int32 和 3,040 个 uint8。`p_aba` 的第 0 行为第一簇、第一个世界、第一轮，主组在物理座 0。换轮时按照 `inputs/*.npz` 的 `station` 和 `ids` 取席，不以物理 0 席总代替主组。一个分片的本地行号需要减去 `dispatch/chunk*.json` 中对应面板的 `lo`。死亡后字段为零，身体池冻结。分片采用两条独立执行路径，先逐字节比较，再按形状、类型和每 4 MiB 有序条带的 SHA256 计算 [批次摘要](rtx0/blocks.jsonl)。

### 再读整盘

```sh
mkdir "$work/restore"
for piece in 0 1 2 3 4 5 6 7
do
    python -B tools/retape138.py "$archive" "$piece" 1 "$work/restore"
    cmp "$work/restore/piece$piece/ledger.jsonl" "restore/piece$piece/ledger.jsonl"
done
python -B tools/fork138.py "$archive" "$work/branches" 30
cmp "$work/branches/divergence.csv" branches/divergence.csv
python -B tools/lifespan138.py "$archive" "$work/stream" 30 prior/meta_genome_v6_observer.zip
cmp "$work/stream/index.jsonl" stream/index.jsonl
python -B tools/carrier138.py "$archive" "$work/carrier" 30
cmp "$work/carrier/fate.csv" carrier/fate.csv
cmp "$work/carrier/history.csv" carrier/history.csv
python -B tools/joint138.py "$archive" "$work/joint" 30
cmp "$work/joint/both.csv" joint/both.csv
python -B tools/still138.py "$archive" "$work/stillness" 30
cmp "$work/stillness/by_place.csv" stillness/by_place.csv
cmp "$work/stillness/check.json" stillness/check.json
python -B tools/spectra138.py "$archive" "$work/spectra" 30
cmp "$work/spectra/snapshots.csv" spectra/snapshots.csv
cmp "$work/spectra/check.json" spectra/check.json
python -B tools/specimens138.py "$archive" "$work/MICROSCOPE.html" "$work/cases.json"
cmp "$work/cases.json" audits/cases.json
```

原始带可还原约 10.32 TB 未压缩字节。按批复读，避免一次性解开。执行环境改变后先比较解包数组和无压缩内容，再检查压缩库、编译器版本与时间元数据。日志的用时、进程号等不用于科学检验。上文 `ledger.jsonl` 中包含 NPZ 容器哈希，需在相同压缩环境下比较。全量交叉指纹、实际设备及故障范围见 [RECEIPTS.md](RECEIPTS.md)。

### 仅重建读数与图文

```sh
python -B - "$archive" "$work" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,str(Path(sys.argv[1])/"tools"))
from ledger138 import write_metrics
from panel138 import bundle, render
from tables138 import verify
archive,work=map(Path,sys.argv[1:])
write_metrics(archive,work/"ledger")
render(work/"EVIDENCE.html",bundle(archive))
print(verify(archive))
PY
cmp "$work/ledger/census.json" ledger/census.json
cmp "$work/EVIDENCE.html" EVIDENCE.html
```

### 如需在相同硬件复演

两端各运行完整的 8 个冻结分片，没有拼接样本。以下给出单个 5080 分片的重放接口。需要 nvcc 和与原审计环境兼容的 5080。另一个设备的 12 线程指纹模式以同样的工作目录及 request 调用 `terminal138.py`，省略 `store`。设备复演只用于核查，严禁据此调整程序、改变样本或改选题面。

```sh
mkdir "$work/fresh" "$work/local"
MG6_TAPES="$work/fresh" python -B src/terminal138.py . dispatch/chunk0.json "$work/local" store
cmp "$work/local/blocks.jsonl" rtx0/blocks.jsonl
```

原始 8 份输入、设备返回、包校验和、逐席索引只用于验证。不可把相同历史重放、两地复演、六席轮换或一次分叉计作新的独立创始簇。
