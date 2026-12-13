# D115 复核

在本目录执行。需要 NumPy、g++、OpenMP、CUDA 编译器和一张适配的 NVIDIA 卡。相邻 D114 按原始目录名只读挂入临时目录。前一部分从头校准 1,517 个程序，后一部分重算新世界并还原归档。比较数据时跳过设备用时。归档封存前先执行校准部分，等 D114 双卡核对结束后继续执行其余步骤。

```bash
sha256sum --quiet -c SHA256SUMS
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
orig=$(pwd)
work=$(mktemp -d)
echo "Replay in $work"
ln -s "$orig"/../development_d114_20261213_1329 "$work/development_d114_20261213_1329"
mkdir -p "$work"/again/{fields,manual}
cp -R src "$work/again/"
cd "$work/again"
for part in design run check; do python -u src/manual_v1.py . "$part"; done
cmp manual.json "$orig"/manual.json
cmp checked_manual.json "$orig"/checked_manual.json
python - "$orig" <<'PY'
import sys,numpy as np
from pathlib import Path
for i in range(16):
    file=f'manual/calibration_{i}.npz'
    with np.load(file) as a,np.load(Path(sys.argv[1])/file) as b:
        for k in ('score','hashes','chosen','worlds','coefficients'):
            np.testing.assert_array_equal(a[k],b[k])
print('calibration reproduced')
PY
for part in prepare run verify; do python -u src/run_d115.py . "$part"; done
python src/assess_d115.py .
python src/confirm_d115.py .
for file in design.json deployment.npy v1_seed0.bin v1_all.bin develop.csv PAIRS.md TABLES.md statistics.json; do
    cmp "$file" "$orig/$file"
done
python - "$orig" <<'PY'
import sys,numpy as np
from pathlib import Path
for i in range(16):
    file=f'fields/dev_{i}.npz'
    with np.load(file) as a,np.load(Path(sys.argv[1])/file) as b:
        for k in ('raw','worlds','genomes'):
            np.testing.assert_array_equal(a[k],b[k])
print('all 16 paired panels reproduced')
PY
python src/training_axes.py .
python -B src/package_d115.py . export
cmp axes.csv "$orig/axes.csv"
cmp AXES.md "$orig/AXES.md"
for file in observer/*; do cmp "$file" "$orig/$file"; done
echo 'observer reconstructed'
python -B src/calibration_d115.py . > calibration_detail.txt
cmp calibration_detail.txt "$orig/logs/calibration_detail.txt"
```

只核对统计量时可以复制 `src/`、`fields/`、`manual/`、`design.json`、`deployment.npy`、两个 `bin`、`statistics.json` 和 `develop.csv` 至空目录，在其中执行 `python src/confirm_d115.py .`。

独立接口只需解压 `meta_genome_v1_observer.zip`，在解压目录执行 `python mg1_shadow.py`。其中 3,072 条逐次记录来自单步开发世界。清单 `release.json` 指明已固定程序和前置归档的摘要，人工复跑不会重写原清单。
