# D130 · 从存档复核

[轻量入口](READ_FIRST.md) · [原始登记](HOLDOUT.md) · [物理细节](PHYSICS.md) · [判决](primary/verdict.json)

以下命令在完整 D130 归档内执行。保留归档只读，重算物写入临时目录。D129 与本目录并列。所有分析均不需要云端操作。实测环境为小端 Linux、Python 3.12.12、NumPy 2.4.3、zstandard 0.25.0、g++ 13.3、OpenMP。只有从零重放 CUDA 才需要 nvcc，本机是 13.1。浏览器测试另需 Playwright 与 Chromium。运行时请启用 Python 断言。

## 输入和证据链

[D127 登记](HOLDOUT.md)在编写身体之前固定，含拓扑、编号、因果干预及判据。[开工清单](logs/opening.log)记录 D129 已封存时的程序列表和上三阶段 SHA256SUMS 摘要。[物理锁](logs/physics.lock)先于四层地形代码。[正式锁](logs/lock.txt)在执行正式样本前冻结整个源码副本、世界表、逐组处理、程序、分配和判据。时间只取本机 UTC。额外诊断和网页在运行中开发，单独列在[解释性脚本清单](logs/analysis.lock)，不参与主判决。合成排障材料的编号起点为 801–807 百万，与正式域及开发域隔离。其程序为无关随机数组。

```sh
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/analysis_tools"
old=$(realpath ../development_d129_20261213_v4)
work=$(mktemp -d)
sha256sum -c --quiet SHA256SUMS
tail -n+2 logs/lock.txt | sha256sum -c --quiet -
tail -n+2 logs/analysis.lock | sha256sum -c --quiet -
cmp "$old/checked/programs.npy" inputs/programs.npy
cmp rtx/evidence.json cloud/out/evidence.json
cmp rtx/blocks.jsonl cloud/out/blocks.jsonl
diff -qr src cloud/src
diff -qr inputs cloud/inputs
cmp request.json cloud/request.json
(cd cloud && sha256sum -c --quiet input.sha256)
```

主程序与独立标量的持久序列分别来自 [tissue.h](src/tissue.h) 和 [mirror.h](src/mirror.h)。独立标量使用 [lockhouse.h](src/lockhouse.h) 与 [judge.h](src/judge.h) 实现物理过程，GPU 采用 [relay.h](src/relay.h) 与 [race.cuh](src/race.cuh)。共享 ABI、常量以及同一套世界与程序字节。两卡**各自先在本机内存把未压缩的结果与独立标量做 memcmp**。主机 30 线程，A100 虚机上的本地标量 12 线程。跨机比对所有批次的有序 SHA256 及整账，不传输云端全池。不同平台不会各自抽种子。不同实现得出相同数值不自动证明地形或能力假说成立。

## 快速评分

```sh
python -u src/review130.py "$PWD" "$PWD/rtx" "$PWD/cloud/out" small "$work/check.json"
cmp "$work/check.json" check.json
python src/score130.py "$PWD" "$PWD/rtx" "$work/check.json" "$work/primary"
diff -qr primary "$work/primary"
python src/certify130.py "$PWD" "$PWD/rtx" "$work/primary" "$work/independent.json"
cmp "$work/independent.json" independent.json
python -B quick/quickcheck130.py "$work/primary"
```

[复核器](src/review130.py)从编号规则重新生成角色、轮换、时钟与处理，检查两机证明、每块 44 字段汇总、55 项分段账和 46 项物理描述。主判决器以每簇各世界的均值为输入。第二个程序不导入仿真、排程、首个统计库或首个评分器，从账单及座次下标重建检验、判断与分母。空分母的检验不能当作通过。轻量版则使用出生账复查。

## 原始事件和内存

```sh
python -u src/review130.py "$PWD" "$PWD/rtx" "$PWD/cloud/out" raw "$work/raw.json"
cmp "$work/raw.json" raw.json
python src/tape4.py rtx/tapes/p_aba-main.mg4 0 0 "$work/first.npz"
python analysis_tools/test_corruption130.py "$PWD/fixture"
```

- `raw` 从所有本地 `.mg4` 还原事件和池，重新构造两套观察账并复查分叉前每拍及界面、六席物理状态和库存。只在内存中分块还原，错误即停止。[分块规则](src/tape4.py)按原数组的小端类型、维度和形状构造头部，将未压缩数据按 4 MiB 切片后顺序拼接 SHA256，再连头部算一次 SHA256。每批的 `summary`、`frames`、`state`、`bills`、`mechanics` 各自有指纹。诊断字段不传给控制器。
- 73 个全寿命日志按面板与处理命名。文件头 `<8sIIQ` 分别是 `MG4LOG01`、时点数、座位数、出生数。每生有独立的两段 Zstd 数据，事件先按字节转置，池逐拍原样。末尾每行 `<QII` 定位偏移及两个长度。`tape4.py` 导出单生全长数组，死后全零事件与不变池只用于校验。活体统计须以实际收费时点为准。失败注入只在合成记录的内存副本上执行。
- 单机组号为世界编号减所属面板的起点。PVP 组号等于世界偏移乘 6 再加主角席号，席号 0–5。主角之后依次是手工、单细胞、初生、错配、独享，再按模 6 环绕。干预分支只改变主角。压缩文件、分组的时间主序数组与逐生账用不同存储布局，不能直接比较文件散列。完整状态偏移可查 [format.h](src/format.h)。
- 检查每生账时，1 卡为 60 刻度。`dead` 为首个致死结算，1 到 5 依次为基础和维护、合成、预演、身体动作、实际后果。折算后 R 为正的能量差，伤害、维持和行动从食物中扣除。粮盘分配在 [receipts.cc](src/receipts.cc) 依同盘真实到达拍重新求最早集合，不看库存掩码。层次、暗栓、改选与观察分支由 [trace130.cc](src/trace130.cc) 核查。

## 机制与网页

```sh
mkdir "$work/aux" "$work/screens"
bash analysis_tools/post130.sh "$PWD" "$old" "$PWD/rtx" "$work/primary" "$work/check.json" "$work/aux"
for folder in descriptive travel lineage examples quick
do
    diff -qr "$folder" "$work/aux/$folder"
done
cmp EVIDENCE.html "$work/aux/EVIDENCE.html"
cmp MICROSCOPE.html "$work/aux/MICROSCOPE.html"
python analysis_tools/test_evidence130.py "$work/aux/EVIDENCE.html" primary descriptive travel "$work/desktop"
python src/test_microscope.py "$work/aux/MICROSCOPE.html" "$work/screens"
```

[谱系检查](analysis_tools/lineage130.cc)直接编译 D129 观察器包。只给七个当前输入字段，按先决定再结算的顺序交付。完整主组含单机、同场原局主角、持续复杂、转安逸及出生安逸，去掉 12 个纯地形字段后，剩下 52 个字段和整池逐拍对原始记录。含干预的生命由带干预的全量独立标量复核。观察器样本再对 16 簇各面板首世界的全部主角轮换做命令行检查。图形测试比较页面与数值表、读取浏览器中的细胞记录并检查网络请求。不同 zlib 或 NumPy 版本可能改变容器压缩字节，实际验证请优先按内容核对。

## 仅为从零复现相同输入保留

要在另一台同型号本机复演，可为原输入创建独立输出目录。下列命令会写入整个压缩日志集。正式评分及读档无需运行这一步。单独重新跑的副本不增加独立样本。

```sh
mkdir "$work/rtx"
python -u src/terminal130.py "$PWD" "$PWD/request.json" "$work/rtx" store
cmp "$work/rtx/blocks.jsonl" rtx/blocks.jsonl
cmp "$work/rtx/evidence.json" rtx/evidence.json
```

上游每代选育复演见 D128 的 REPLAY.md，手工校准和观察器冻结见 D129 的 REPLAY.md。所有正式计算都只使用原先持有的 A100 和本机。网页、便携读本、分析和复核不会申请、释放、重启或停止云会话。

## 判决后按盘位和首拍再核对

正式统计完成后，按[事后记录](posthoc/METHOD.md)逐生读接触，核对独立的路径表、逐层食物和出生账。此处不调用控制器，不增加仿真。具体检查项见[复核脚本](posthoc/reconcile130.py)和[表格检查](posthoc/check_report130.py)。离线图表只需便携包中的数据。重建 `tables` 需要完整归档。

```sh
(cd posthoc && sha256sum -c --quiet software.sha256 && tail -n+2 started.txt | sha256sum -c --quiet -)
python -B posthoc/routes130.py . rtx "$work/tables"
diff -qr posthoc/tables "$work/tables"
python -B posthoc/reconcile130.py . > "$work/reconciliation.json"
cmp "$work/reconciliation.json" posthoc/reconciliation.json
python -B posthoc/switch130.py . "$work/SWITCH.html"
cmp "$work/SWITCH.html" posthoc/SWITCH.html
python -B posthoc/test_switch130.py . posthoc/SWITCH.html "$work/switch_screens"
```

[打包入口](posthoc/pack130.py)调用冻结的[读本生成器](analysis_tools/bundle130.py)，另外纳入单列的事后诊断、复核中断记录和续验说明。打包后在空目录验所有文件、出生表、观察器实录及首拍图。完整归档内可运行下列指令，生成副本到新路径。

```sh
python -B posthoc/pack130.py . "$work/v4_review.zip"
cmp "$work/v4_review.zip" v4_review.zip
```

若 Python 或压缩库版本不同，解压后比较内容和包内 SHA256SUMS。首次本机额外原始日志复读于六人 ABC 的进度 2,304 / 3,072 后收到 SIGTERM，退出码 143。程序没有打印断言失败。原因未知，保留[原进度](logs/restore.incomplete.log)和[记录](logs/restore.note)。完整核验从第一个单机世界重新开始，使用未变的 `src/review130.py`。两次读同一批原始证据，没有重开正式世界。

[补充复核](logs/supplement.log)在空目录恢复正式评分、对照第二套统计程序、逐生轻量表及观察器。[上游清单](logs/previous.log)核对了 D113–D129 的指纹与 16 份主组程序。为减小文件缓存占用，对已关闭的日志给过[只读缓存建议](logs/cache.log)，不改文件内容。
