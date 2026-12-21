# 复用与复核

在本目录运行。程序会把缓存、临时文件和用户目录指向本目录。先在 shell 中限定数值线程。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
"$P" -B verify.py
sha256sum -c checksums.sha256
```

## 批量调用

```python
from gpu_engine import Engine, init
import numpy as np

init()
w = 2048
engine = Engine("quad", w, mode="B", start=8201, calm_healthy_only=True)
dna = np.zeros((w, 61), dtype="f")
j = np.arange(w, dtype="i")
jobs = np.column_stack((j % 3, j % 16, j * 0))
engine.prepare(dna, jobs)
engine.launch(16500)
values = engine.collect()
print(values[0], engine.stats)
```

- 每行一个世界，jobs 三列为场地、流的零基索引、NoPlastic 标志。Quad 使用 0、1、2，crawler 使用 3。start 仅接受 8201（16 条训练流）、8217（8 条验证流）和 8001（8 条开发流）。同一部署实例的身体、模式、世界数和流库固定。
- `prepare` 每次都从出生状态重置。首次调用会编译并捕获。图内使用同一组设备地址，换候选仍可复用。分段调用 `launch` 时总拍数最多 16500。审计默认开启，`collect` 在批末同步检查每子步累积的错误。
- A 模式输入 60 个 float32，返回健康、风暴、适应、纯读、修复五段速度（mm/s），60 秒直立、存活秒数占比、全程直立、成功、断连检查次数。仅完整 330 秒解释这些指标。纯读前一拍冻结慢更新，NoPlastic 从 60 秒开始冻结突触。
- B 模式 60 个 float32 使用固定阈值，61 个使用可演化阈值。返回 ρ、V₃、K、ρ_star。球心、掌握度和状态分别位于 `engine.atlas.c`、`.q`、`.slots`。B 全程按秒更新，保持探索与练习调度。默认风暴及伤病开启，`calm_healthy_only=True` 关闭两者。
- 设备从当前进程可见的 cuda:0 选择。只实测过 RTX 5080。其他卡需重新测显存、速度及闭环误差。

## 证据

`raw/train.npz` 记录基因、每条生命的分项、得分、更新后均值与标准差、审计和累计墙钟。audit 最后一轴依次为世界数、全批最大接触数、单世界最大约束数、异常世界数、断连检查次数、非零次数、触发迭代上限的世界数。每代每个身体单独记录。

`raw/selection.npz` 包含 12 个候选、独立验证各场各种子的分项及资格。最高分无条件冻结，平分取枚举靠前者。数学回归和物理边界检查见 `results/audit.json`。原生及 GPU 分项记录的轴依次为候选、场地、种子、指标。

`certify.py` 提供 replay、evolve、bench、cold、report 分阶段入口。复核已签结果请使用 `verify.py`。分阶段入口会写测量和报告，evolve 会复用训练检查点并保护已冻结文件。正式计时以 `results/timing.json` 中的本次运行时间戳为准。
