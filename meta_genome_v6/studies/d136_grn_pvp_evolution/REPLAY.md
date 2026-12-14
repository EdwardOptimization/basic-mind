# 复核 D136

所有命令从本档目录启动，结果写全新临时位置。主样本均为训练世界。源程序在 [src](src)，逐拍复核与读数脚本在 [analysis_tools](analysis_tools)。训练根清单为 [start.sha256](start.sha256)，补充审计代码清单为 [analysis.sha256](analysis.sha256)。额外回读只从档内得到的受试程序和原输入重算。环境需小端 Linux、Python 3.12、NumPy、zstandard。重新模拟使用 g++、OpenMP，若使用本机 CUDA 路径还需 nvcc。网页测试另用 Playwright 与 Chromium，独立观察器无此依赖。

## 无需 GPU 的归档核对

```sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python analysis_tools/archive6.py . readonly
sha256sum --quiet -c start.sha256
sha256sum --quiet -c analysis.sha256
python analysis_tools/receipts6.py . 136 | cmp - receipts.json
work=$(mktemp -d)
python src/review136.py . "$work/verified" full
cmp "$work/verified/locked.npy" checked/locked.npy
cmp "$work/verified/verification.json" checked/verification.json
python analysis_tools/science136.py . "$work/pedigree"
cmp "$work/pedigree/leaders.npy" science/leaders.npy
cmp "$work/pedigree/trace.json" science/trace.json
python analysis_tools/behavior136.py samples "$work/decoded"
cmp "$work/decoded/first_trials.csv" behavior/first_trials.csv
cmp "$work/decoded/anatomy.csv" behavior/anatomy.csv
python analysis_tools/tape6.py samples/main-00.mg6 134 0 "$work/main.npz"
```

每个 `samples/轴-簇.mg6` 文件按第 1、128、256 代排序，每代 64 行。行号从 0 开始，第 134 行是末代世界偏移 6。只存首名一席的 128 个 int32 字段与完整 3,040 B 池，按时间排列。该行原始席号在同名 npz 的 position 中。同名 npz 还含三代整组候选、每场四席号、寿终账目、第三路径检验量和 SHA256。有序列名见 [index.json](samples/index.json)。

- 各谱系的代内数组分别在 rtx80 或 rtx48、cloud0–7 的 out、scalar 下。fingerprints 四列顺序为 64 世界、全部 2,048 场四人排列、128 份紧凑程序和有序寿终读数。book 与 census 的下标 0 包含全群，1 是首名。scores 为实际盈余合计，owners 为用于选择的供分者索引。rank 为首名、精英池大小、正盈余程序数和首名供分者。各数组从 0 编号。
- [science/evidence.npz](science/evidence.npz) 的 merit 依次存储当选行、供分行、实际与归属盈余、最高分并列数。strata 将每簇每代各轴的当选行按四类环境拆账。两者首三维为簇、代、轴。策略输出名次不能用来还原未选择的动作后果。
- [behavior/first_trials.csv](behavior/first_trials.csv) 的 plain_correct、direct_correct、correct 仅在同一已发生的决策点用现有打分的局部排序核对第一动作，前两者没重走后续轨迹。各项切除的收益比较须以单独闭环分叉为准。
- [display/differences.csv](display/differences.csv) 是初代与末代各自当选行的基因差距，混合了亲代选择和遗传变化，不能解释为某一个体一生中的变异量。

## 全部模拟重放

```sh
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_WAIT_POLICY=PASSIVE
python src/witness136.py . "$work/scalar"
mkdir "$work/rtx80" "$work/rtx48"
python src/breed136.py . part80.json "$work/rtx80"
python src/breed136.py . part48.json "$work/rtx48"
cp part80.json part48.json "$work"
python analysis_tools/collect136.py "$work" "$work/samples"
python analysis_tools/behavior136.py "$work/samples" "$work/recount"
cmp "$work/recount/first_trials.csv" behavior/first_trials.csv
```

CPU 独立见证从构造初代、抽世界和座次开始，不使用 GPU 的父母或分数做输入。运行末尾会与已存在的同名结果逐数组核对。不同机器应比较解包后的数值、裸字节和逻辑指纹。时间、压缩容器、编译产物和环境版本可以不同。复核无需更改云端会话。

## 事后工作分工读数

补充方法只读取训练首名原有 MG6 卷，不执行任何动作。脚本在 [posthoc](posthoc)，生成时点见 [描述性程序清单](logs/descriptive.txt)。当时训练和繁衍归属已确定，手工格点已锁定。C++ 从零重建每生每个分裂身份，NumPy 另以物理位和出生时间戳构造键。后者按每轴最小簇号的 12 个固定位置对账，同时故意写坏运动耦合以测拒绝路径。两条路径均把生命周期内同地址的不同占用分开。

```sh
sha256sum --quiet -c descriptive.sha256
python posthoc/test_function6.py samples
python posthoc/function6.py samples "$work/use"
cmp "$work/use/usage.csv" use/usage.csv
cmp "$work/use/by_cluster.csv" use/by_cluster.csv
```

- census.npz 的 raw 维度依次为谱系、第 1/128/256 代、64 生、13 项工作与 17 个计数。后两维的定义由 roles 和 measures 标识。both 最后三维是行工作、列工作与两个交叉计数。第一个为在同一生也曾执行列工作的细胞所贡献的行工作事件数。第二个为执行过两种工作的身份交集数。CSV 的 also_ 与 cells_also_ 为对应行归一后的值。空分母留空。
- 背景接通按发放位的最近一次工作或背景写入识别。delta_ 为与同帧其余在池平均的差，每事件先舍入到百万分之一再汇总，恰半时远离零。身体取决策后的在池快照。分裂与背景在同拍发生时，母位的耦合使用分裂后的状态。持有时间门限不表示该状态在余生一定存续。
- chosen_by_input 指直接输入加入后相对局部动作的改选。chosen_by_echo 指内部拍相对直接输入后动作的改选，可能撤销前者。both_contrast 指最终动作与未加直接输入及内部拍时的差。它们都是现有打分的本地排序变化，不重新模拟后果。aged_changed 指改选时发送者本地写入年龄超过 20，不能单独归因于它。

可在同一工作目录用新构建的标量与 GPU 库复查位域映射。

```sh
PYTHONPATH="$PWD/analysis_tools" OMP_NUM_THREADS=1 python report_tools/test_flags6.py "$work/scalar/scalar.so" "$work/rtx80/gpu.so"
```
