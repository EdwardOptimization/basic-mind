# Phase 7D-3 · 混合执行器与事件记忆

完整实测结论见 [阶段交接](../../docs/V4_PHASE7D3_HANDOFF.md)。工程入口在本目录，配套权重、训练收据和物理子步在 [阶段归档](../../results/native_embodied_brain_v4/phase7d3/)。本阶段复用 7C-bis 的考场与执行顺序，保留 7D-1 和 7D-2 作配对基准。

## 离线复核

在含上游记录的项目根目录、原 Python 环境中执行

```bash
python -B native_embodied_brain_v4/phase7d3/recheck_7d3.py --readonly --full
```

- 保留 Python 断言。原环境为 Python 3.12.12、MuJoCo 4.0.0、PyTorch 2.11.0+cu130、NumPy 2.4.3。原主跑、两次复演与子步旁听使用 16 线程。单线程延迟和硬件相关，复核会重新测量。不要使用 `-O` 或移动上游的清单、公开仓和封存目录。
- 本地复算全部源文件与归档摘要、冻结及开封序列、训练收据、元基因历代繁衍、重叠谱系、CPU 控制核对照、时间序列和风险统计。比对两次独立复演保留的全量记录，逐回合重构子步摘要，重放公开流上的策略输出。`--full` 另跑旧版和新版九项门禁、移植单测，独立重算训练域伺服反例及留出轨迹的感官反事实。复核不访问云端、不重训、不再次开封主盲测。门禁中的合成试验和空手装置仅供测试。
- `python -B -m native_embodied_brain_v4.phase7d3.evidence.summarize` 独立核查归档中的派生表。`evidence/` 在主跑冻结后添加，仅读入已经确定的模型和轨迹。其输出与源代码均纳入最终 `SHA256SUMS`。不要向只读归档使用写入选项。

## 可执行链和隔离

1. `upstream.py` 固定上游指纹。`EVAL_PLAN.md` 早于实现与采样。`collect_common.sh` 生成共享五感与四臂训练分片、校准并拟合静态 VLA。原生臂按 `develop → refine → develop --final` 顺序完成初睡、48 回合再采和整合。训练固定一次，保留全部训练分片摘要和账本。
2. `collect_contact.sh → pack_contacts → world_model → validate_dream` 对应 40 组接触序列、感官拟合与训练域验证。所有原生控制共用 `v4_7d3_brain_agent.py`。梦中候选、空手影子和实际执行均调用 `move` 及 `local_response`。`sensory.py` 与 `genome.py` 实现风险和替换规则。
3. `meta_export.py` 从已计费的数据生成闭环代理和基因输入。`meta/PROTOCOL.json` 规定双卡分工。`launch_dual.sh` 为本轮现有会话专用启动记录，复核无需调用。`meta_worker.py` 完成 12 条独立谱系和统一决赛，`meta_verify.py` 从创始群体逐代验算离散选择。重叠两条谱系单列。继承仅涉及 32 个字节，控制网络、感官网络及五成员预测模型仍须单独学习或加载。
4. `run_phase7d3_benchmark.py` 依次执行 `--freeze-only`、`--primary` 和独立进程的 `--load-models`。第二个独立进程 `audit_execution.py --load-models` 使用 CPython 的返回值通知旁听原版考场。均不覆写已经存在的开封或输出文件。`evaluation.py` 隔离学习和评测，主要、诊断和空手回合分账。
5. `audit_results.py` 逐字节验证摘要和每个科学浮点叶值。`evidence/` 从原记录另算两族配对统计、B 慢态交换、C 预测风险与子步冲击错位、G0 比较和发育保护。额外事件、风险和传感器复算仅用于解释，不能选择模型。计时、进程模式和本次新开销单列。校验范围见交接报告。
