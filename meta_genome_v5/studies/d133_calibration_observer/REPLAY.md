# D133 复算和独立部署

本页的入口均以 D133 档案根目录为起点。向空白目录写输出。解压观察器只需支持 C++17 的 g++ 和 Python 标准库。重做全部开发分析需 NumPy、zstandard、g++ 的 OpenMP 支持。复算设备部分还需匹配显卡的 nvcc，网页回归使用 Playwright 可启动的本机 Chromium。所有 `*.npy` 和 `*.npz` 均可用禁用 pickle 的 NumPy 打开。

## 只用现有档案，不跑设备

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
tmp=$(mktemp -d)
python src/archive5.py . readonly
python src/review133.py . "$tmp/checked" full
cmp checked/programs.npy "$tmp/checked/programs.npy"
python src/development133.py . "$tmp/biology"
cmp biology/gap.csv "$tmp/biology/gap.csv"
python src/factor133.py . "$tmp/grid"
cmp grid_analysis/effects.csv "$tmp/grid/effects.csv"
python src/pathways133.py . "$tmp/pathways"
cmp pathways/terrain.csv "$tmp/pathways/terrain.csv"
python src/page133.py . "$tmp/panel.html"
cmp CALIBRATION.html "$tmp/panel.html"
python -I -S -B observer/mg5_shadow.py
python -I -S -B observer/mg5_shadow.py --case 127 --out "$tmp/one.bin" --graph "$tmp/one.jsonl"
```

观察器输入只带实际历史，不含正确动作、对手、世界号或隐藏状态。`observer/README.md` 说明自定义输入的逐字节格式。`observer/v5.i8` 中各程序按 0 到 15 排列，分别与 `freeze/main-xx.i8` 逐字节相等。代表人的编号来自创始簇。观察器仅含完整体主组。要部署其它角色，还需要 `freeze/SEALED.json` 中的对应终身限制。

## 从选育终点重跑手工校准

复算所需的首轮候选由 `hand133.py` 和 `witness133.py` 分别生成。`inputs/locked.npy` 存 D132 末代 8 个角色及未选育的 blank。`inputs/leaders.npy` 是各簇各代各制度首名。对手顺序、网格、预算和破平约定见 [先验设计](factorial/GRID.md)。下列命令在一个新目录里用本机 GPU 复算两份调度清单，再用 30 线程 C++17 独立重建。每份调度清单的全部簇都已在两张卡分别跑过。此操作不涉及远端资源。

```bash
trial="$tmp/trial"
mkdir -p "$trial"/rtx{6,10}
cp -R inputs "$trial/"
for n in 10 6
do
  python src/grid133.py "$trial" run$n.json "$trial/rtx$n"
done
python src/witness133.py "$trial"
python - "$trial" <<'PY'
import sys,numpy as np
from pathlib import Path
for p in sorted(Path("scalar").glob("grid*.npz")):
    with np.load(p) as x,np.load(Path(sys.argv[1])/p) as y:
        assert x.files==y.files
        for k in x.files:
            assert x[k].dtype==y[k].dtype and x[k].shape==y[k].shape
            assert x[k].tobytes()==y[k].tobytes()
PY
```

`screen`、`runoff` 的每行保存单机、四人两种原始整数 R 总和。首轮行号即手工参数编号。第二轮按 `screen_rank` 内的 1,024 个入围者重排。`runoff_rank` 直接给出原始参数编号。`*_hashes` 依次为每批完整程序表、世界、对手排程、分席行号、干预条件、全部 64 个寿终字段的原始字节 SHA256。标量见证独立枚举 16 位组合和对手安排，从每次出生的末尾体力计算排名。云端按块取回，清单和逐块摘要在 `cloud*/chunks`。

## 复核时点和发育轨迹

`development/validationxx.npz` 按 [战场 2，世界 2,048，条件 95，寿终 64] 保存逐生结果。条件顺序见 `checked/review.json`。前十个是冻结角色，其次为 13 个干预。stop 首趟后启用。其余开发域干预自出生起启用。最后 72 个条件来自 8 个角色的 9 次历史测点。结合锁定末代共 10 个测点。此处所有观测都在手工联合冠军产生后执行。`biology/cost.csv` 分开保留食物、受伤、基础、运动、细胞、边、合成、预演和零下限修正。每生逐项和严格等于 R。过低收益被截成零的差额没有计作食物。

[再读档案](COVERAGE.md)的名字为 `coverage/簇号_战场_角色.mg5`，记录受试者从出生到寿终的每个时刻。每个文件 2,048 生，按世界顺序排列。肉身座次由同名 `*.npz` 中的 `seat` 给出，逐拍文件只收录受试本人一席，提取时席号为 0。下面抽出簇 0 四人主组的编号 6 的出生（从 0 开始），同时演示如何用观察器复核其公开部分。

```bash
python src/tape5.py coverage/00_four_main.mg5 6 0 "$tmp/contact.npz"
PYTHONPATH=src python - "$tmp" <<'PY'
from package133 import *
d=Path(sys.argv[1])
with np.load(d/"contact.npz") as t:
    (d/"history.bin").write_bytes(sensory(t["events"],20))
    (d/"expected.bin").write_bytes(public_tape(t["events"],t["state"]).tobytes())
PY
python -I -S -B observer/mg5_shadow.py --seed 0 --trace "$tmp/history.bin" --out "$tmp/recovered.bin"
cmp "$tmp/expected.bin" "$tmp/recovered.bin"
```

`coverage133.py` 和 `pathways133.py` 分别是额外全池记录与解压复查入口。`coverage/*.json` 记录各批全局指纹、大小和原始顺序。`*.npz` 的 `opportunities` 按 [世界，64 趟，3 层，事件] 排列，事件名在同名 JSON 中。计时 `waiting` 是从 1 起的实际触达丰盘拍数之和，含耗尽。对应平均值按实际丰盘触达次数作分母。安逸期的任意非零方向直接取食，不据其第一拍读数解释混叠记忆。记录位置含死后冻结区。

额外传输基准仅用 D131 地形，说明见 [传输测试](transport/REPLAY.md)。所有实机核验均重用已有云端会话。档案未作第三方时间认证。

## 检查记录

两个网格批次先汇总为 `gpu_check`，只含双卡比较。独立标量到齐后，`checked` 才是三路核对并用于封装的版本。两版程序、冠军表和晋级表逐字节一致。`logs/selfcheck.log` 记录在新目录独立执行本文的联合选拔、成本、参数分解、交互页面、标准库自检、样本 127 和从四人赛抽取受试者历史的重放。账单和分解依赖已存的开发域寿终数据。

显微镜的首次浏览器检查在观察器压缩包生成前启动，日志 `logs/micro_test.log` 记录输入文件尚不存在。成包后同一检查通过，见 `logs/micro_test2.log` 和 `observer_check_ui/browser.json`。没有替换样本、页面或权重。

## 细胞谱系附加复核

[按出生重追突触](lineage_view/MICROSCOPE.html) 在已封存观察器的相同 8 个样本上增加端点谱系、结合码、强度历史与接通和改选跳转。额外页面与测试不写入观察器压缩包。共检查 124 颗出生细胞、178 条有向连接、1,506 次接通、87,039 个在池突触时刻。浏览器走时间序列逐条登记，Python 从完整池反查状态。[核验清单](lineage_view/cross.json)

```bash
python lineage_view/src/biography5.py observer/MICROSCOPE.html "$tmp/lineage.html"
cmp lineage_view/MICROSCOPE.html "$tmp/lineage.html"
python lineage_view/src/test_biography5.py "$tmp/lineage.html" "$tmp/addresses.json"
cmp lineage_view/cross.json "$tmp/addresses.json"
python extras/ancestry133.py . "$tmp/kinship"
cmp ancestry/summary.csv "$tmp/kinship/summary.csv"
```

谱系检查独立于原开发域评分，共用已有接触和寿终记录，说明见 [直接母子与其他突触](ancestry/PEDIGREE.md)。
