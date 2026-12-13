# D114 复核

在本目录执行，保持原件只读。Python 3、NumPy、g++ 和 OpenMP 足够。约 83 亿次独立实现的动作更新，原始结果的摘要逐条核对。两卡比对含每轮全部身体计数的摘要，入选者保留完整计数。

```bash
sha256sum --quiet -c SHA256SUMS
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
srcdir=$(pwd)
work=$(mktemp -d)
echo "Replay in $work"
cp -R src fields design.json h100.json rtx.json "$work/"
cd "$work"
python src/verify_d114.py . build
for part in rtx h100; do
    python -u src/verify_d114.py . "$part"
    cmp audit_"$part".json "$srcdir"/audit_"$part".json
done
mkdir rerun
cp -R "$srcdir"/rerun/{fields,design.json,h100.json,rtx.json} rerun/
python src/assess_d114.py .
for file in cross.json summary.json TABLES.md time.json curves.csv; do
    cmp "$file" "$srcdir/$file"
done
python - "$srcdir" <<'PY'
from pathlib import Path
import sys,numpy as np
for name in ('contracted.npz','development.npz'):
    with np.load(name) as new,np.load(Path(sys.argv[1])/name) as old:
        assert new.files==old.files
        for k in new.files:
            assert old[k].dtype==new[k].dtype
            np.testing.assert_array_equal(old[k],new[k])
    print('reproduced',name)
PY
python -B src/pairing_d114.py . > pairing.txt
cmp pairing.txt "$srcdir/logs/pairing.txt"
```

## 重新生成某一分区

另用临时目录，复制 `src`、`design.json`、`rtx.json`、`h100.json`，建空的 `fields`。使用 `python src/run_d114.py . rtx.json` 或 `python src/run_d114.py . h100.json`，需要 CUDA 编译器及对应架构。第二张卡使用 `rerun` 下互换的分区清单。清单名 `h100` 沿用提交前的分区标签。实际设备在每份 `npz` 的 `device` 和 `arch` 字段，云卡为 A100。不要在原件再执行。
