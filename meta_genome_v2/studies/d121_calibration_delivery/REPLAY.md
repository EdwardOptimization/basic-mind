# D121 离线复算

在本目录使用空输出目录。需要 Python、NumPy、小端 Linux、支持 OpenMP 和 C++17 的 g++。使用上游的只读 D119 数据核对账本格式，校准和开发材料都在当前目录内。观察器独立自检不需要 NumPy。重放不调用云端，也不扫描其他候选。

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c --quiet SHA256SUMS
target=$(mktemp -d)
python -B audit/check_ledger.py ../development_d119_20261213_1644
python -B src/verify121.py . "$target"
python -B audit/blocks.py . "$target" prepare
python -B audit/blocks.py . "$target" check
for p in deployment.npy release.json scalar.json dev.csv choices.csv groups.json axes.csv
do
    cmp "$p" "$target/$p"
done
diff -rq observer "$target/observer"
python -B audit/chart.py . "$target"
cmp known_differences.csv "$target/known_differences.csv"
cmp predictions.csv "$target/predictions.csv"
python -B audit/report.py . "$target"
cmp REPORT.md "$target/REPORT.md"
```

- 第一项检查故意修改重建的运动费和死亡码各一次。日志里 `check=1007` 是预期拒绝。所有改动发生在内存中的一次性副本。
- `verify121.py` 校验既有双卡输出、全量分块摘要、手工校准分数及样本、开发结果和观察器。它重新构建规则、世界及选定的基因。为完全相同的压缩字节请使用相同 Python、zlib 和 NumPy 环境。换平台时以数组内容、未压缩正文和 SHA256 为准。开发比较不是训练分数。`audit/chart.py` 另行以逐生命账单重算各差值，并在开发域完整重放 v2 和 tuned 的实际轨迹。
- `rtx/rowNN.npz` 与 `a100/out/rowNN.npz` 均有 16,384 行校准的 `surplus`、`moves`、64 份 `blocks` 统计摘要、入选 `rule`、七臂程序 `held_fixed` 和每个开发世界的 `chart`。计时字段不参与跨卡判断。规则排列见 [rules.py](src/rules.py)。
- 在 RTX 5080 上需要从头重放所有手工规则时，执行 `mkdir "$target/local"` 再执行 `python -B src/calibration.py . local.json "$target/local"`。相同硬件和输入会从同一个只读矩阵重算。无需访问已封存的终验。

另做只读的额外整块见证。在得到任何校准结果之前固定块 j 的核验初始化为 (13j + 3) mod 16。每个 256 行手工块在一批完整的 1,536 个世界用 CPU 重建所有身体的全部 36 项结果摘要及逐候选分数。此项覆盖每个手工程序至少一批，和预先规定的高分与分层检查会重合，不重复计分，任何信息不送入选育。

