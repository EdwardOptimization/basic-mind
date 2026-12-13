# D128 · 从空目录复核

本批所有命令以阶段目录为当前目录。Python、NumPy、C++17、OpenMP，重放加速部分另需 nvcc 和 NVIDIA GPU。所给脚本不需要现有实验目录写权限。使用新目标路径，避免覆盖旧证据。

```sh
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/independent"
proof=$(mktemp -d)
python independent/review128.py "$PWD" "$proof/verified" full
cmp "$proof/verified/locked.npy" checked/locked.npy
cmp "$proof/verified/verification.json" checked/verification.json
python independent/population128.py "$PWD" "$proof/readings"
diff -qr "$proof/readings" readings
python independent/curves128.py "$PWD" "$proof/EVOLUTION.html"
cmp "$proof/EVOLUTION.html" EVOLUTION.html
sha256sum --quiet -c SHA256SUMS
```

## 复演全部原谱系

重新生成某卡数据时，从零开始。下例对两个分片各执行一次，运行时序不参与摘要。

```sh
for n in 80 48
do
  mkdir "$proof/rtx$n"
  python src/breed128.py "$PWD" "part$n.json" "$proof/rtx$n"
done
python independent/witness128.py "$PWD" "$proof/scalar"
python - "$proof" <<'PY'
from pathlib import Path
import numpy as np, sys
new=Path(sys.argv[1])
for group in ('rtx80','rtx48','scalar'):
    for original in sorted(Path(group).glob('*.npz')):
        with np.load(original) as x,np.load(new/original) as y:
            assert set(x.files)==set(y.files)
            for k in x.files:
                assert x[k].dtype==y[k].dtype and x[k].shape==y[k].shape
                assert x[k].tobytes()==y[k].tobytes()
PY
```

主实现以一条 CUDA 线程执行一个个体，在每个物理拍汇聚所在组的申请。参考实现以展开整数细胞、单独版场地和先收集后结算的 C++ 逻辑重算，30 线程并行不同的局。两者共享字段声明、固定物理常量、NumPy 的伪随机数实现及输入/输出 ABI。独立脚本分别生成群体、场地表、座次、选择、交叉和变异，不用主卡的父母表、名次或末代字节作为输入。程序在写完每份独立结果之后才拿对应主卡结果对比。真实执行使用本机 5080 的 80、48 及云端 A100 的 48、80，分别由命令行指定，传输输入、回执和 SHA256 位于两个 cloud 子目录。复查无需连接云端。

## 数组与补充读数

- 每条逻辑谱系一个 NPZ。前四个逐代 SHA256 依次覆盖世界、赛程、群体、32,768 份出生汇总，每生 44 个 int32。对照卡与标量各存一套。保留原始每代每行得分、归属、父母、群体与首名合计、首末基因、变异位点计数。标量额外给出四种地形的首名拆分。基因长度 304，不带任何终局组织。book 的 DEAD 汇总列是死亡原因代码之和，死亡人数取逐生布尔值另计。训练没有落盘一万亿拍的内存图像。
- [原比赛回读](independent/READBACK.md)以同一轮实际出赛的四人重解，首末代 16 簇 × 8 个条件 × 2 代 × 128 个世界 × 4 个体共 131,072 次出生。两种实现逐拍核对，所有 64 趟结束时完整私有池逐字节核对，额外校验首名合计。前缀占用和末代活体拓扑分开。series 的 time 是当趟已计费时间戳之和，仅以非零判别是否经历过该趟。topology 是第 32、128、512、1,024 拍后的冻结图，上报寿终图时排除死者。
- [全群检查](independent/CENSUS.md)逐代比对全体逐生摘要，重建各类行为是否表达的频率。新的重放和时点均不增加选育暴露量。回读使用已归档的本机 rtx80/gpu.so，在新硬件上可从上述新编译目录读取。检查时将 part48.json、part80.json 与两个新 rtx 目录置于同一新根目录。

```sh
cp part*.json "$proof/"
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python independent/ecology128.py "$proof" "$proof/history"
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python independent/census128.py "$proof" "$proof/census"
```

census128.cc 在编译时从同目录的 Python 脚本使用 src/ 下的只读字段声明。末代赢家在不同选择条件和不同对手中生成，原训练分只用于核对，不能决定对实际新拓扑的判断。

## 固定输入读基因

[探针条件](independent/PROBES.md)与环境完全分离。每个谱系从原始创始群重建，要求每代全体基因散列等于原记录。对所有程序的手算门输出保留有符号整数，正值才对应允许。复算不用设备。

```sh
python independent/pressure128.py "$PWD" "$proof/probes"
cmp "$proof/probes/expression.csv" probes/expression.csv
cmp "$proof/probes/coverage.json" probes/coverage.json
```
