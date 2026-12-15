# Native Embodied Brain V4 · Phase 7D-2

[交接报告](../../docs/V4_PHASE7D2_HANDOFF.md) · [预登记](../../results/native_embodied_brain_v4/phase7d2/EVAL_PLAN.md) · [冻结清单](../../results/native_embodied_brain_v4/phase7d2/FROZEN.json)

本目录独立训练并评测 7D-2。物理、世界构造器、原生 A/B/C 评估函数和 VLA 直接引用上级的 `phase7c_bis`。所有检查点均按 `weights_only=True` 加载。以下命令从项目根目录运行，使用 Python 3.12、MuJoCo 4.0、PyTorch 2.11 和 NumPy 2.4，复演旁听用到 CPython 的 `sys.monitoring`。不依赖远程 GPU。

## 只读复核

```bash
export M=native_embodied_brain_v4.phase7d2
export C=native_embodied_brain_v4/phase7d2
export R=results/native_embodied_brain_v4/phase7d2
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
sha256sum --quiet -c "$R/SHA256SUMS"
cmp "$R/upstream.before.json" "$R/upstream.after.json"
python -B -m "$M.audit_results"
python -B -c "from $M.audit_results import timing_report; print(timing_report())"
python -B -m "$M.transfer_diagnostics"
python -B -m "$M.readout_audit"
python -B -m "$M.validate_dream"
python -B -m pytest -q -p no:cacheprovider "$C/tests" native_embodied_brain_v4/phase7c_bis/tests/test_phase7cbis_gates.py
```

`audit_results` 校验两份复演，逐世界核对账本、统一候选代价、SPIBB 替换、受体与训练一致性，再计算四项主检验和独立的四项降伤检验。`timing_report` 对齐物理子步。`transfer_diagnostics` 只读实测训练轨迹及评测结果。`readout_audit` 只回放旁听器保存的 Full 公开感官与命令，静态比较保持点和反事实读出，不执行新物理。`validate_dream` 只使用训练域内的留组轨迹。工程测试中固定的 7C-bis 场景夹具只用于断言，不参与训练或评测得分。

## 实施记录

以下是生成本轮证据的顺序。原归档有一次性写入保护。仅需复核时用上面的命令。训练采集、主跑和两次独立复演均已完成，不能通过覆盖或删掉锁文件重开留出场。

1. 第一次写入 `EVAL_PLAN.md`，锁定摘要，运行 `upstream.py` 记录原件。`collect_common.sh` 分别执行公共视觉与感官采集、四臂有账本采集、独立适配器校准、VLA 训练。
2. 对三个原生臂分别运行 `develop ARM`、`refine ARM`、`develop ARM --final`。ARM 为 `NativeBrain_V4_7D2_Full`、`V4_Flat_NoSlowCortex_Abl` 和 `V4_Unconstrained_NoInnate_Abl`。均按 `python -Bu -m "$M.develop"` 等模块方式执行。中间的 48 回合纳入每个策略的预算。`first_sleep.pt` 早于 C 形成本体阻尼旁路，旧快照读入时未启用的旁路严格为零。最终三臂均有已登记的旁路张量。
3. `collect_contact.sh` 在 40 个训练世界上各采集 33 条轨迹，和已有 40 条公共探针合计 1,360 条。运行 `pack_contacts`、`world_model` 和 `validate_dream`。前 34 个世界训练，后 6 个仅作开发验证。监督信号仅来自传感器和已发出的控制。部署模型使用 5 个成员，每成员有逐拍状态与冲击头，以及共享本次控制历史的长时结果头。
4. 运行原版门禁与本轮开封前测试。`run_phase7d2_benchmark --freeze-only` 绑定预登记、训练材料、源码、测试和唯一检查点。`--primary --threads 16` 以排他方式写入 `PRIMARY_STARTED.json` 后调用原装评估函数。第二次尝试和持久性采用原版重新采样。计时函数独立切为单线程测量，再恢复原线程数。
5. 两次独立进程分别是 `run_phase7d2_benchmark --threads 16 --load-models "$R/v4_7d2_models.pt"` 和 `audit_execution --threads 16 --load-models "$R/v4_7d2_models.pt"`。后者只对已返回的物理量作外部旁听。两次计数均从零开始，不重采训练数据。实物按 120 拍、影子按 60 拍计，每个控制拍有 3 个 MuJoCo 子步。

## 读数约定

- 破损、碰撞峰值和原版成功条件只在评测与事后对账中使用。训练端没有物体或机构真值。规划器从公开意图通道选择对应空手夹具，不读取句柄中的惯量。影子沿用第一帧视觉编码，夹具只返回本体量，外接触输入为零。
- `planning_telemetry` 中每个候选的 `dynamics` 依次记录影子前悲观分、感官收益、成员标准差、风险、归一化先验距离、14 个位移与风险预测量、首两拍各 3 个冲击预测量。感官量没有牛顿单位。安全比较使用加上影子代价后的 `objective`。
- `paired_worlds.csv` 以同种子同世界为行，`phase_comparisons.csv` 以阶段与策略臂为行。`planner_pairs.csv` 对齐 Full 与 PriorOnly 的每次替换。`matched_cuts.csv` 对齐有单因子干预的 380 回合。另 60 条成年/婴儿配对直接比较完整轨迹摘要。`independent_statistics.json` 使用独立的按键连接、精确二项检验和 32 次整组符号翻转复核统计。
