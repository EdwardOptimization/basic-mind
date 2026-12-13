# D116 离线复核

在本目录运行。需要小端主机、Python、NumPy 和 C++17 的 g++ 与 OpenMP。前置快照与数据均只读。命令只复核本次固定的 8,192 个世界和归档中的所有程序。不会联网、启动训练或增加测试实例。浏览正式结果见 [GATES.md](GATES.md)。

```bash
set -euo pipefail
sha256sum --quiet -c SHA256SUMS
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
orig=$(pwd)
sha256sum --quiet -c prepared.sha256
work=$(mktemp -d)
echo "Replay in $work"
cp -R src design.json rtx.json a100.json "$work/"
ln -s "$orig/fields" "$work/fields"
cd "$work"
python -B src/format_d116.py >format.txt
cmp format.txt "$orig/logs/format.txt"
python -B -u src/run_d116.py . replay fields
python -B src/verify_d116.py .
python -B src/assess_d116.py .
python -B src/confirm_d116.py .
for file in cross.json statistics.json per_seed.csv GATES.md TABLES.md PAIRS.md AXES.md axes.csv; do
    cmp "$file" "$orig/$file"
done
python - "$orig" <<'PY'
from pathlib import Path
import sys,numpy as np
with np.load('scored.npz') as a,np.load(Path(sys.argv[1])/'scored.npz') as b:
    assert set(a.files)==set(b.files)
    for key in a.files:
        assert a[key].dtype==b[key].dtype
        np.testing.assert_array_equal(a[key],b[key])
print('all final results reproduced from the frozen files')
PY
```

不具备编译器时可以省略 `python -B -u src/run_d116.py . replay fields`，这会跳过逐个动作的独立标量重建。其余命令仍核对两卡记录、由动作推导真实后果、重算八项预定比较和描述性表格。

## 各类证据

- `prepared.sha256` 绑定程序、协议、时点和输入。`design.json` 内有全体世界编号、世界数据与程序数据。后两者按 C 顺序，以小端 uint32 和 int8 原始字节作 Base64 编码。控制器冻结源与 D113–D115 一致，未编入教师、训练和候选选择。
- `fields/{rtx,a100}_NN.npz` 各 16 包。每包 `records` 为 33 × 512 × 64 个逐生命计数，`trace` 为 33 × 512 × 1,024 个 uint16 逐尝试字。位布局在 [PROTOCOL.md](PROTOCOL.md) 末尾。`detail` 为该包首个世界每个程序逐动作记录，完整 16 字段由独立重放恢复。`hashes` 逐块保存程序、世界、计数、全字段和紧凑动作序列的 SHA256。每块顺序为程序、块内的 64 个世界、动作序号、字段。记录格式见 `src/mg1_field.h` 的 `log_event` 与 `log_end`。
- 两卡各自把全体 16 字段和独立实现直接逐元素比对，再保留 SHA256。跨机器将逐次紧凑记录直接比对，并核对完整轨迹的每块摘要。未在磁盘存两份未压缩全字段。代码中 `src/lock_witness.cc` 和 `src/mg1_alternate.h` 独立重写了身体和世界。`src/confirm_d116.py` 从紧凑的逐次记录起算，按负向子集和另算符号翻转尾数。
- 统计表对应 `per_seed.csv` 和 `statistics.json`。首次打开后不再更换对照、样本、统计阈值或评分协议。

## 上游选择与世界隔离

当 D113 至 D116 四份归档都保存在相邻路径时，可从本目录执行 `python -B audit/verify_genome_lineage.py ..`，将输出和 [audit/lineage.json](audit/lineage.json) 比对。这段只读程序独立检查跨轮的源文件、冻结顺序所依据的摘要、80 个末轮程序、16 个初始程序、各手工网格胜者、512 个配置和唯一的时点分叉干预。它用奇数映射在 32 位整数环中的逆元还原世界编号。摘要不能充当第三方时间戳或保证从未有其他未归档运行。

离线图表的生成脚本是 [genome_view.py](../../../../fast_track/embodied_cell_evolution/development/genome_view.py)。图表只读已复核的 `statistics.json`。页面不是验收的输入。
