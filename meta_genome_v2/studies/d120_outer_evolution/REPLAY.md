# D120 证据与离线复算

本目录为只读快照。在本目录运行，输出指向另一个空位置。需要 Python、NumPy、小端 Linux、支持 C++17 和 OpenMP 的 g++。可选图需要 Matplotlib。下列命令不调用云端。

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c --quiet SHA256SUMS
target=$(mktemp -d)
python -B audit/finish.py . "$target"
python -B audit/profile_train.py . "$target"
python -B audit/plot.py "$target" "$target"
python -B audit/report.py . "$target"
for file in training.json generations.csv finalists.npy training_paths.csv universes.csv epochs.csv genetic_drift.csv REPORT.md
do
    cmp "$file" "$target/$file"
done
```

`finish.py` 重建每代创始分布、样本、归属、双亲和突变并核对各自的摘要。它也检查两卡结果、选育谱系和已归档的 CPU 证据。要重新生成标量证据或逐拍核对，接着执行下列耗时命令。每个输出路径仅接受一次新写入。

```bash
python -B audit/check_cpu.py . elite "$target/witnesses"
diff -rq witnesses "$target/witnesses"
python -B audit/checkpoints.py . "$target"
cmp checkpoints.csv "$target/checkpoints.csv"
python -B audit/terminals.py . "$target" --cpu
cmp leader_ticks.csv "$target/leader_ticks.csv"
python -B audit/history.py . "$target"
cmp instant.csv "$target/instant.csv"
```

首尾代的首名以原训练条件重放，不引入新世界。去掉 `--cpu` 会另行编译本机 CUDA 内核，对照已归档的首名身体矩阵和独立标量的逐拍结果。若需用标量重算所有中间代的落选者，可以在 `audit/check_cpu.py` 用 `all` 替换 `elite` 并指定另一个空路径。此时每一代都核全体账单摘要，文件的样本数量会不同。

## 全量索引

- 主要任务 `rtx.json`、`a100.json` 已配平五条轴。对端回放分别为 `a100_peer.json`、`rtx_peer.json`。每个 `npz` 代表一个完整宇宙。云端的解包文件在对应目录的 `out/` 下。跨卡比较剔除 `gpu` 和 `elapsed` 两种计时，其余八项逐个核对。
- `scores` 为 192 × 256 个基因在 384 次出生上的 R 总和，单位刻度。`attribution` 指定实际负责分数的行，`rank` 是被选中的行，`weights` 是每代该行的字节。`parents` 保存每次向下传递的双亲行，含克隆。`ledger` 为每代首名 384 份身体统计之和。`evidence` 依次为当代基因、世界、所有个体 36 项统计、实际首名 36 项统计的 SHA256，按连续小端字节。`population` 依次汇总实体动作、损伤次数、预演、否决、休眠、唤醒和存活数。
- `generations.csv` 为每代按归属获胜者的实际账单以及归属分数。`universes.csv` 为无繁衍资格数、重组亲代及首尾漂移。`training_paths.csv` 为全种群和首名分列的训练曲线。`genetic_drift.csv` 的 0–3 行组是四个隐单元，4–15 行组依次对应 12 个读出头。相对首代首名变化只描述程序字节，不据此声称机制的因果贡献。`leader_ticks.csv` 每行是一名首尾代胜者在本代 384 个世界的实际轨迹，含预演是否有历史后继，压缩前后各有摘要。死亡码 1–4 按生存及维护、预演、肉身动作和损伤区分。
- `finalists.npy` 的轴是初始化、组、字节。组顺序为 broad、fixed、repeat、fixed24、sham 和 blank。后续一律传递最后选定的 304 B。没有传递身体、原型、票据、记忆、能量、环境状态或随机数状态。
[单步条件诊断](audit/instant.cc)只重放原始触感与真实后果。每次确实付费时，在当时身体副本里分别清空后继痕迹、后继危险或后继收益，仅重算这一次意图。第一种还屏蔽当前拍写入的后继，原动作首选、次选和付费门必须完全不变。副本立即丢弃，不产生后续后果。附加的 `instant.csv` 分别计撤销与新增否决，不可相加，不作长期因果收益检验。
