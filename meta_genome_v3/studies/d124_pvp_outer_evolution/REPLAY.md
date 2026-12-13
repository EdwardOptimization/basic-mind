# D124 检查和重放

只读包内复核用 `sha256sum -c --quiet SHA256SUMS`。检查单个输入可用 `sha256sum -c --quiet protocol.sha256`。完整重放必须在新的工作目录进行。保留 src、audit、HOLDOUT.md、PROTOCOL.md、local.json、cloud.json 和 protocol.sha256。不要把产物写回原目录。

依赖为 Python 和 NumPy，分析图另需 matplotlib，CUDA C++17、g++、OpenMP，小端机器。运行环境见两侧 meta.json。固定随机流时须检查世界、排位和基因数组的字节摘要。以下命令里的 WORK 为新目录，WG 为机器上已配置的 with-gpu 入口，只复用在线指定会话。云端另一份执行仅在授权的已有 A100 上运行。

```bash
cd "$WORK"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
sha256sum -c --quiet protocol.sha256
mkdir rtx
python -u -B src/select124.py . local.json rtx
"$WG" bash src/ship.sh src cloud.json a100
python -u -B audit/audit124.py . 0 8
python -u -B audit/audit124.py . 8 96
python -u -B audit/endpoints124.py .
python -u -B audit/ecology124.py .
python -u -B audit/recover124.py .
python -u -B audit/review124.py .
python -u -B audit/feedback124.py .
python -u -B audit/page124.py .
```

## 证据对应关系

- [主控](src/select124.py)仅以每行各世界正盈余之和进入 rank。输出文件名为条件和两位编号。每个 npz 的 scores 按代和程序行，owner 为分配额来源，winners 为实际被选行，dna 为各代入选程序，parents 和 mutation 描述到下一代的遗传。pop 及 leaders 为该代全群和入选者自己的 48 项实际统计，列名见 [forge.py](src/forge.py)。trace 的 6 列依次为基因矩阵、世界表、座次、全员逐生统计、入选者逐生统计、当代 8 个轮换世界统计的 SHA256。signed int32 溢出前已转为 int64 汇总。
- 两边主次任务顺序分别见 [5080](local.json) 和 [A100](cloud.json)。不把重新执行得到的压缩文件文件级哈希当作跨设备数值校验。计时字段独立保存，其余数组比较 dtype、形状和每个字节。实际对局对比与训练计数各一次。GPU 轨迹可由输入完全重建，并核对原始 trace。
- [独立重建](audit/audit124.py)自己实现父本排名、乱序归属、交叉、变异、环境描述和席位抽样。独立 C++ 用 [展开标量身体](src/check.h)、[逐人顺序发放](src/arena_ref.cc)和[另写的记录器](src/records.h)。每条谱系核对 9 × 65,536 + 247 × (8 × 256 + 248 × 4) = 1,340,704 次出生，不含另行重复的首末代校验。除这些样本外不声称所有落选行均由 CPU 重算。首次检查把抽签后的行号大小误作排名顺序，在首份亲本表即失败。旧见证与日志保留在 [precheck](precheck/)，正式复核改用排名。选育源码与实际谱系未修改。
- [首末代逐拍复算](audit/endpoints124.py)按入选者原始座位重建三名对手和对应世界，和独立 C++ 对比每拍 48 字及每生 48 项。独立抽取的主角轨迹还须和原始入选统计 SHA256 一致，再用 [价格与库存检查器](audit/probe.py)从事件反算。events/leader.csv 包含整局摘要和主角的申请归因，npz 是四种条件 0 号初始化前八个世界的重演样本。抢空时写入指任一票据的父或子整数估值发生变化，纯量化余数和使用计数的变化未计入。
- [追加观察范围](audit/SCOPE.md)约束逐代分层。[ecology124.py](audit/ecology124.py)重构原输入，要求 4 个原始 SHA256 全部一致再记录每代每行有建槽的出生次数，以及整场四人中有过建槽的个体数和本个体是否建过子槽的交叉统计。只使用同一轨迹的描述性拆分。新建不含首次父单元分配。private 每人有独享定额，分组仅用作共同世界的比较。
- [空堆首槽边界](audit/frontier.cc)与[向量重算](audit/gate124.py)不依赖读出运行环境。16 位局部输入为 [8,0,0,0,年龄,0,0,0,意外,意外,伤害,上次反馈,能量,0,0,距离]。年龄、意外、伤害各 0–16，反馈 −16 至 16，能量 −8 至 16，距离 0/4/8/12/16。总计 20,266,125 种，是可能历史的超集，并未假设均匀出现。另报上次反馈仅为 −16/0/16 时的子范围。首拍年龄、意外、伤害、反馈与距离均为 0，能量特征为 −1。最高分 ≤ 0 可证明首槽在对应输入范围内不会长出。只有实际经历才可证明其余情况可达。


补充的 [反馈约束](audit/feedback124.py) 把上界收紧。第一次形成子槽以前，所有票的局部预期都为零，即使父估值已更新。对上次伤害，意外变 16、损伤取 min(16, floor((3h+24)/4))、末次反馈为 −16。对非负后果，意外变原值的一半向上取整、损伤取 floor(3h/4)，末次反馈允许 0–16 任意整数。穷举所有更新路径的三元组集合，年龄每个未结算与结算拍各算一次，年龄达到 16 且集合达到不动点后无需外推。首拍余额档固定 −1、距离为 0，其后仍允许所有余额和距离。该界限仍可能包含不可达组合。它不调用任何场地或读取下一时刻。这个补充只用于解释已经看过的训练轨迹。
