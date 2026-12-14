# D132 复算路径

本目录由原始双卡归档、独立标量、原场同代逐生审计和事后分析四部分组成。下面从本目录出发。输出路径必须在只读档案之外，临时目录和二进制均可重建。Python 运行环境含 NumPy、zstandard。浏览器测试另需 Playwright 与 Chromium。C++17 的 g++ 支持 OpenMP，CUDA 版本的 nvcc 需支持目标架构。

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
sha256sum -c --quiet SHA256SUMS
python src/review132.py . "$tmp/checked" full
cmp checked/locked.npy "$tmp/checked/locked.npy"
python analysis_tools/retape132.py . "$tmp/retape"
cmp retape/verified.csv "$tmp/retape/verified.csv"
python analysis_tools/expression132.py . "$tmp/expression"
cmp expression/program_counts.csv "$tmp/expression/program_counts.csv"
python analysis_tools/chemistry132.py . "$tmp/chemistry"
cmp chemistry/same_contacts.csv "$tmp/chemistry/same_contacts.csv"
python analysis_tools/science132.py . "$tmp/science"
cmp science/leaders.npy "$tmp/science/leaders.npy"
python analysis_tools/microscope5.py . "$tmp/MICROSCOPE.html"
python analysis_tools/page132.py . "$tmp/EVOLUTION.html"
```

`checked/locked.npy` 是 [16,9,384] 的有符号 int8，第二轴按 main、sham、unicell、nosynapse、private、nonplan、blind、neutral、blank。每个创始簇的 blank 为共同初代的第 0 行。`science/leaders.npy` 是 [16,256,8,384]，保存每代按该轴繁衍规则的首名。记录号从 0 开始。选入门槛是当代全部受试程序各自 128 次出生的正盈余总和严格大于 0。

## 自初代开始

两份排程各跑一次可重建一张卡的全部数据。每代先按世界号、对局、座位固定顺序，再对计分。先前使用实际设备对调分工各跑全量。运行下列命令不涉及远端资源管理。

```bash
mkdir "$tmp/rtx80" "$tmp/rtx48"
for n in 80 48
do
  python src/breed132.py . "part$n.json" "$tmp/rtx$n"
done
python witness_fix/witness132.py . "$tmp/scalar"
```

独立标量从初始随机种子自建 DNA、世界、席次和亲本，单独编译另一份地形、身体和结算。每条谱系自始至终计算后才访问卡端输出比较。原始训练用 `src`，正式标量用 `witness_fix`。两版本差别见 [诊断补丁](diagnosis/trace.patch)。整场 64 个汇总字段以 little-endian int32 内存顺序计算 SHA256。全部有序对局指纹与排程、DNA、选拔、繁衍、计量均在原始 NPZ 内。`science/fingerprints.csv` 可逐行检查四个全代指纹。没有保存十亿生的全量逐拍池，不能仅从哈希恢复一个任意个体。

## 从任意对局复现

以下示例只读已完成的谱系及其亲代分数重建某一场。完全独立的亲代验证须用上节整条标量流程。

```bash
PYTHONPATH=analysis_tools python - "$tmp" <<'PY'
from review132 import *
out=Path(sys.argv[1])
s,t,h,bout_team,axis=0,255,6,3,"main"
tag=f"{axis}-{s:02d}"
p=read_line(Path("."),tag,True)
g=found(s)
for u in range(t):
    rank=order(s,u,p["scores"][u],axis=="sham")[1]
    g=cross(s,u,g,rank)[0]
eq(fingerprint(g),p["fingerprints"][t,2])
w=maps(s,t)[h:h+1]
r=teams(s,t)[64*h+bout_team:64*h+bout_team+1]
flag=change(1,CUTS[AXES.index(axis)],private=int(axis=="private"))
a,f,x,_=run(Path("scalar/scalar.so"),g,r,w,1280,flag,True,1)
pack(out/"race.npz",summary=a,events=f,state=x)
PY
```

上例末行运行时需同机兼容动态库。移机时将 `scalar/scalar.so` 改为上节重建目录的库。

## 首名的原场逐拍记录

- 原卡端结果重放文件生成命令为 `OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 python probe_src/collect132.py . "$tmp/samples"`。可在末尾另加 `main-00` 等标签只取一条谱系。按 0、127、255 代分别重算完整一代，再锁定首名出现的四人场次。每 32 场对摘要、事件和池作直接字节比较及 4 MiB 分条 SHA256，另外用独立清单逻辑检查图和能量。
- `samples/main-00.npz` 的 `key`、`roster`、`index` 分别为世界、四个原场程序行及首名座位。`bank` 是三个测点的全部程序，`scores` 与 `audit` 为四席记录，`growth` 和 `skill` 为首名记录。`samples/index.json` 给出维度和列名。`growth` 中 `alarm` 是触发逆向信用的拍数，对应 TRACEBACK，非告警次数。`moved` 在发育表中要求动作已发出。内核 `MOVED` 可含已判定但在运动付费时死亡的候选。
- `samples/main-00.mg5` 按测点、再按世界存首名。`python analysis_tools/tape5.py samples/main-00.mg5 262 0 "$tmp/example.npz"` 读取末代第 6 号世界。这里第 0 席是文件里唯一保存的首名，原来在哪一座须查 `index`。事件矩阵为 [1280,96]，完整私有池为 [1280,2528]，包括死亡冻结与从未使用的空间。`retape/verified.csv` 提供 1,536 批次原字节指纹。读档复核无需 CUDA。
- `analysis_tools/graph5.h` 的第三条核对路径只从新生时的局部初始表达和逐拍事件重建图，逐字节比对三根边、化学标签和转发状态。未重算初始表达。`audit5.cc` 还检查真实死亡、卵黄与五类费用。`logs/graphdamage.txt` 有故意破坏副本的负测试。`test_microscope5.py` 和 `test_page132.py` 在无网络请求的 Chromium 中读取实际数值和交互控件。
- `analysis_tools/expression132.py` 的固定输入探针不进入外循环。`expression/*.npz` 包含对 256 代 × 256 程序的 14 个签名输出与真实入选掩码。`chemistry/same_contacts.csv` 保留前后两次首尝的拍号、结合码、发放码和两种评分下的动作。详见 [机制拆账](MECHANISM.md)。

## 诊断与恢复记录

[原始失败](logs/scalar.log)和[首个脱敏最小样例](diagnosis/minimal.npz)保留。最初独立程序对预演付费中断的两个暂定值留零。修复后重算 D132 的所有代，身体和卡端计分都没有改动。`regression/src/probe131.py` 是 `analysis_tools/recheck132.py` 的独立执行副本，先调用原 D131 校准入口，再调用 D132 预演途中死亡的反例。两张卡各与当地标量复核，输出见 [checked.json](regression/checked.json)。

执行修正版全量见证时，宿主进程在 22 条完整谱系后返回 143，原因未确认。未接受部分写入或跳过任何残代。原日志为 `logs/scalar2.log`。在同一动态库和同样 30 线程下，用 `diagnosis/continue132.py` 先校验全部 22 条已完成谱系，再从第 23 条的第 0 代算到第 128 条终代。见 `logs/continuation.txt` 和 `logs/scalar3.log`。此次部署未涉及停止、续租、重置或修改云端守护。

## 无环境观察器与补充的同席复算

```bash
python analysis_tools/blind132.py . "$tmp/sensory"
cmp sensory/checked.csv "$tmp/sensory/checked.csv"
python analysis_tools/pressure_view132.py . "$tmp/pressure" full
cmp pressure/checked/averages.csv "$tmp/pressure/averages.csv"
```

观察器只处理能直接按原样部署的 main、sham 和 private，覆盖三个时点的全部首名接触记录。它使用与 `witness_fix` 完全一致的标量身体和另一份事件图核验。单测 `analysis_tools/test_receipts5.py` 另用 D131 的本机校准样本测试，包括抹去 12 列物理诊断量后重建全部动作、故意破坏 32 个物理字段或私有状态样本和全部 64 个寿终汇总字段。日志 `logs/test_receipts.txt` 中逐条错误是预期拒绝。`logs/blind.txt` 保留补齐 `analysis_tools/mirror.h` 前的依赖缺失，`logs/blind2.txt` 为实际从头运行。

补充干预只使用主组初代和末代原赛程，不引入新选择。见 [设计](pressure/DESIGN.md) 和 [复核](pressure/REPORT.md)。独立复算见 `pressure/src2/pressure132.py` 和 `pressure/A100.json`。第一次云端脚本在任何对局开始前检查了还未初始化的线程数，原始失败日志保留，第二版在第一次实际执行前验证为 0、执行后验证为 12 [差分](pressure/check_timing.txt)。

## 同一个体的载荷交换

```bash
python analysis_tools/transfer132.py . "$tmp/relay"
cmp bridge/data/receipts.csv "$tmp/relay/receipts.csv"
python analysis_tools/payload132.py "$tmp/relay" "$tmp/relay_ui"
cmp bridge/view/totals.csv "$tmp/relay_ui/totals.csv"
python analysis_tools/test_payload5.py "$tmp/relay_ui/BYTE.html" "$tmp/relay" "$tmp/browser"
```

`bridge/data/*.npz` 以 `index` 映射 `chemistry/same_contacts.csv` 的从零起始行位置。每行 `answer` 为 258×8 个无符号字节，取值顺序见 `bridge/data/verified.json`。索引 0–255 只替换中继载荷，256 只替换脉冲，257 两项都换。`bridge/specimen.bin` 为从 `samples/main-00.mg5` 读取编号 259 并逐拍水平拼接事件小端字节和 2,528 B 私有池的连续流。
