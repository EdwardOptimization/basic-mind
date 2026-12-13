# D122 · 复核说明

在当前归档目录运行。原始输入、主体代码、见证、分析方法及双卡请求均由 [frozen.sha256](frozen.sha256) 固定。它早于本地和远程正式执行，封存时另生成整包 SHA256SUMS。旧记录、输出路径和输入路径均应保留。无需重新申请算力。仅重算已打开的四个固定面板也不能产生第二组独立证据。

## 仅用已有证据核对终验

验证环境为小端 Linux x86-64，Python 3.12.12，NumPy 2.4.3，zstandard 0.25.0，g++ 13.3.0，OpenMP，GNU coreutils。保留 Python 断言。工作目录外需要一个可写、可加载动态库的空目录。此路径不调用 CUDA、网络、训练程序或控制器。

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c --quiet SHA256SUMS
target=$(mktemp -d)
python -u -B src/review122.py . "$target"
python -B src/judgement.py "$target" "$target"
python -B src/attest122.py . "$target" "$target"
diff -rq audit "$target"
```

1. [review122.py](src/review122.py) 逐项重建编号、随机流、噪声、转折时刻与基因来源。检查两卡每个 64 世界块的输入指纹、总账、30 字事件原文指纹、压缩前的四字记录指纹、快照及单步副本掩码。耗时不作比较。解码所有本地记录后由 [recount.cc](src/recount.cc) 独立计算开锁、后段、食物、损伤、每一笔扣费、死亡、整生与各段统计。该物理复算以已做出的动作为条件。
2. [judgement.py](src/judgement.py) 从上述记录生成 10 项裁决、16 组分子、各对照、账单、训练轴、窗口与单步描述。样本量为 16 组，保留死者。门槛、方向和辅助口径见 [HOLDOUT.md](HOLDOUT.md) 与 [PROTOCOL.md](PROTOCOL.md)。
3. [attest122.py](src/attest122.py) 只从 A100 的生命原账重建 507,904 条总账、各组分子，以子集和枚举精确尾部，按抽样次数矩阵重建 100,000 次重抽的全部整数分子。检查分子、概率、分位数和判定。独立脚本只需 NumPy 及标准库。若只需第二个统计见证，可对现有汇总运行 `python -B src/attest122.py . audit "$(mktemp -d)"`。
4. 两次相同环境的复算应逐文件一致。不同压缩库或 NumPy 版本可能改变 NPZ 容器，应另核解包后的数组、形状、类型与 [peer_blocks.csv](audit/peer_blocks.csv) 的原文指纹。

## 单测

以下只使用合成输入和无关权重。最后两个伪造检测分别破坏一次反馈和一次边界，在标准错误输出两次 `record failed physical reconstruction` 是预期拒绝。需要本地可运行的 CUDA 编译环境，不能把合成试验当独立终验。

```bash
testdir=$(mktemp -d)
g++ -std=c++17 -Wall -Wextra -Werror -Wno-unknown-pragmas -O1 -fopenmp \
    -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
    -no-pie src/proof122.cc -o "$testdir/proof"
"$testdir/proof"
PYTHONPATH=src python -B - "$testdir" <<'PY'
from forge import compile_lib,sys
for name in ('gpu','cpu','independent'):
    print(compile_lib(sys.argv[1],name,'relay'))
PY
python -B src/tests122.py "$testdir"
python -B src/fixture122.py "$testdir"
python -B src/test_statistics.py
```

## 已执行的逐拍复核与留存边界

[exam.py](src/exam.py) 读取本机 [local.json](local.json) 或云端 [cloud.json](cloud.json) 中锁定的文件列表，在各自主机上编译 [CUDA](src/relay.cu) 和 [标量重写](src/relay_ref.cc)。每个块的全部结果在内存直接比较。独立实现的主体见 [witness.h](src/witness.h) 与 [legacy/scalar.h](src/legacy/scalar.h)。同历史按 [stage122.py](src/stage122.py) 重演，比较分叉前每个事件、边界身体、入拍条件、早死缺失和各项干预约束。具体保留项见 [数据字典](DATA.md)。

若确需在相同型号 5080 上核查原始字节，可另给 `python -u -B src/exam.py . local.json "$target"` 一个全新的空输出目录。它重建 `*.npz`、`records/` 及本地编译文件，原目录全程不写。逐块逐数组比较，跳过 `seconds` 计时。压缩前字节以 `compact` 和 `trace` 为准。离线结论复算只需第一节的命令。远程作业已完成，不需要重新提交。

## 附加描述与交付接口

下列脚本放在 [explain](explain/) 下。它们在两卡执行后不再调用控制器环境。分析计划见 [SCOPE.md](explain/SCOPE.md)。读数、可视化与观察器自检都不影响裁决。解包观察器只重放已有的四个样例，不补采身体。

```bash
extra=$(mktemp -d)
mkdir "$extra/readout"
python -B explain/exposure.py . "$extra/readout"
python -B explain/veto.py . "$extra/readout"
python -B explain/bridge.py . "$extra/readout"
python -B explain/static.py . "$extra/readout"
python -B explain/food.py . "$extra/readout"
python -B explain/crosscheck.py . "$extra/readout"
diff -rq descriptive "$extra/readout"
python -B explain/observer_check.py . ../development_d121_20261213_v2/meta_genome_v2_observer.zip
python -B explain/view.py . "$extra/readout" "$extra/index.html"
python -B explain/report.py . "$extra/readout" "$extra/report.md"
cmp EVIDENCE.html "$extra/index.html"
cmp REPORT.md "$extra/report.md"
```

[exposure.py](explain/exposure.py) 取已有审核表，逐生命验证抵达前死亡、抵达后死亡、存活无盈余和正盈余四类互斥且完整。固定四次尝试一个时点的生存曲线包含边界上刚死亡的扣减。计算首次边界以后同分叉的 R 差时，分母既列原出生数，也列同一批抵达者。每个世界只在本组比较一次。若在颜色、字体或系统缩放不同的设备上阅读，可打开 [EVIDENCE.html](EVIDENCE.html) 切换面板，数字不依赖渲染。

[veto.py](explain/veto.py) 每个抵达者最多取一次共同历史之后的首次真实否决机会。要求此前的两份紧凑事件流逐字段一致，首选、次选、后继预测、已计预演费、堆负载和父地址一致。未发生否决的配对核对所有记录及整生总账。结果保留物理接触与当场致死两种可能。差值刻度除以 64 转为能量。已打开的四个面板样例和紧凑记录不允许用于再次挑基因。

[bridge.py](explain/bridge.py) 按实际存活状态分层，并在每个世界验证切换前、切换后和截零差额之和等于 R 差。[static.py](explain/static.py) 读取静态负载及已冻结的手工系数。[food.py](explain/food.py) 对转折后的每份大额食物只记首个未满足条件，并用实际结算的正值重新校验总数。它从相同的账单读取已执行动作，不补采反事实。后三项在计分后追加，未纳入主要判决。

本地查看交互页可以直接打开 [EVIDENCE.html](EVIDENCE.html)。已安装 Playwright 和 Chromium 时，在可信的本地环境运行 `python -B explain/check_view.py . "$extra"` 可检查控件、桌面和手机布局以及没有远程请求，截图只写入临时目录。浏览器属于可选依赖。脚本仅打开本地归档页。
