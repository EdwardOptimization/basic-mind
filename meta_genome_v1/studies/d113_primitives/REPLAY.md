# D113 · 离线查看与复现

需要 NumPy、g++、OpenMP、地址与未定义行为检查支持，NVIDIA GPU 和 nvcc。两卡计算的非时间摘要已保存在 `fields/`。早先的文件名 `h100_run.npz` 表示第二个分区，硬件以其中的 `machine` 为准，实际为 A100。下列命令在新建目录重做程序测试，从归档的两卡结果核对独立标量，再重跑本机档。首次本地开发、检查用的文件保留在 `pilot/`、`check/` 和 `local/`。

```bash
set -euo pipefail
orig=$(pwd)
sha256sum -c --quiet SHA256SUMS
work=$(mktemp -d)
cp -r src fields "$work/"
cd "$work"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ src/mg1_checks.cc -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -o check
./check >checked.txt
cmp checked.txt "$orig/logs/check.txt"
python src/run_d113.py . prepare
cmp design.json "$orig/design.json"
python src/verify_d113.py .
cmp result.json "$orig/review/result.json"
mkdir -p device/fields
cp rtx.json device/
python src/run_d113.py device rtx.json
python - "$orig" <<'PY'
import numpy as np,sys
with np.load('device/fields/rtx_run.npz') as a,np.load('fields/rtx_run.npz') as b:
    for k in ('raw','detail','digests','edges'):np.testing.assert_array_equal(a[k],b[k])
with np.load('detail.npz') as a,np.load(sys.argv[1]+'/review/detail.npz') as b:
    for k in b:np.testing.assert_array_equal(a[k],b[k])
print('rebuilt')
PY
```

另一张卡以空目录和自己的清单替换 `device/` 和 `rtx.json`，核对同样四个数组。跨设备验证要求两份设备名均来自实际运行。纯本地重建不会生成第二种硬件的计时。
