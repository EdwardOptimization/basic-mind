# V5 · Phase 9C

从项目根目录执行一次离线核验。

```bash
python3 -B homogeneous_zygote_v5/phase9c/recheck_9c.py --readonly --full
```

需要 Linux、Python 3、NumPy、G++ 13、OpenMP、libclang、Git 和上游封存树。仅在临时目录构建，不需要 CUDA、Colab、图形或网络。保留原始目录结构及只读位。程序依据封存字节重算并打印科学结论，工程核验成功允许科学结果为负。

## 路径与可信边界

- `base.hpp`、`world2d.hpp`、`kernel.hpp`、`match.hpp` 定义物理和在体计算。`UNTIED=0/1` 选择同一构建树中的两种细胞。`ARENA_CELLS` 决定物理分配容量，单生接受的 cap 再限制实际生长。
- `ast_gate.py` 用 libclang 检查两版入口、字段、作用域和指令读取。`unit.cpp` 检查物理和隔离，`parity.cpp` 与 8C 逐步对照。`candidate.cpp` 仅提供可实现性见证，不参加选育。
- `preflight.py` 单独还原开发数据，再由 `protocol.py` 锁定前置和预登记文件。`evolve.py`、`pedigree.py` 保存全部选择轨迹与决选。`parallel.sh`、`remote.py` 是原始实验记录，离线复核不调用它们发起选育。
- `benchmark.py` 验证两道冻结锁。`benchmark.plans()` 调用 `design.layout()` 构建任务表，`unpack` 按固定顺序解包小端整型台账。`panels.py` 定义列，`trial.cpp` 仅做干预和旁听。不要再次执行开封命令。
- `inference.py` 与 `stats.py` 固定全族。`analysis.py`、`ledger.py`、`overview.py` 在原始台账上作解释，不增删假设。动作序号见 `panels.ACTIONS`。`openwater.cpp` 为零代谢误差台架。`sensitivity.py` 仅在临时副本中做墙体修正及纯内部输出切除的事后开发诊断。
- `recheck_9c.py` 验证完整 SHA、权限、两道锁、上游指纹、全部选择行、三端证据、全部原始门槛和 Holm 判定。重建 ASan/UBSan 单测、4,096 生 CPU 私池、全部可实现性与生长样本、零奖赏与事后诊断、全部 29,568 条留出记录。反捷径复核读取完整封存扫描，另在 212 个分层内每层每礁重算 16 个地址。离线复核不重新选育，不访问隔离的异构世界。
- 如需额外重算两个完整反捷径扫描，可在本目录运行下方无写入封存区的命令。完整开发扫描已在正式训练前独立重算。
 
```bash
python3 -B - <<'PY'
import tempfile
from preflight import reproduce
with tempfile.TemporaryDirectory() as tmp:
    reproduce(tmp)
PY
```

原始验证环境、数值结果及已知的短场边界问题见 `docs/V5_PHASE9C_HANDOFF.md`。
