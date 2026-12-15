# Native Embodied Brain V4 Phase 7D-1

使用仓库根目录运行以下命令。训练使用本地 CUDA。评测和复演在 CPU 上执行，默认 16 个 PyTorch 线程，延迟测试临时切换至 1。环境为 Python 3.12.12、NumPy 2.4.3、PyTorch 2.11.0+cu130、MuJoCo 4.0.0。没有云端依赖。

## 核验已有实验

```bash
bash native_embodied_brain_v4/phase7d/run_phase7d1.sh verify
```

该命令使用 `weights_only=True` 载入新旧两份权重，重算原始记录中的分数、配对检验、实际回合、权重和源代码指纹，检查独立复演并运行新旧九项门禁与补充测试。它要求保留 7C-bis 的两份基线归档。若只需核对文件，在仓库根目录运行 `sha256sum --check --quiet results/native_embodied_brain_v4/phase7d/SHA256SUMS`。

## 独立复演

```bash
bash native_embodied_brain_v4/phase7d/run_phase7d1.sh replay
```

这会在 `results/native_embodied_brain_v4/phase7d/` 下写独立时间戳文件，自动与主跑比对。等价的显式命令如下，`--out` 须是新文件名。`FROZEN.json` 和单文件权重足以运行策略和造梦，不会读取原训练图像或训练示范。

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=results/native_embodied_brain_v4/phase7d
python -B -m native_embodied_brain_v4.phase7d.run_phase7d1_benchmark \
    --threads 16 --load-models "$R/v4_7d1_models.pt" --out "$R/explicit_replay.json"
```

- `evaluation.py` 直接使用 7C-bis 的场景、评测函数和规划器。`raw_transcripts` 对环境返回的每个字段依次计入字段名、类型、形状和连续内存字节。`audit_results.py` 核对原始摘要、汇总、规划参数及训练来源，并区分历史训练量与本进程实际执行量。
- `python -B -m native_embodied_brain_v4.phase7d.audit_execution --name separate_check` 在 CPython 3.12+ 以 `PY_RETURN` 旁听同一冻结复演，在同目录生成两个新文件。接触记录按各组的物理调用顺序排列，步号和子步号从 0 起算。C 的每个世界先是两次尝试，随后仅在第二次通过时有三个持久性回合。监测器对每个回合统一记录各挡力阈值，解释时应依据该装置的原版判据。
- `python -B -m native_embodied_brain_v4.phase7d.transfer_diagnostics` 仅用现有训练片段与评测记录重算机制诊断，结果写到标准输出。该步骤需要 `training_shards`。同一状态估算伺服驱动力，没有模拟另一条碰撞轨迹。

## 训练复现

在保留上游和原始 7C-bis 依赖、且**没有** 7D-1 训练结果的独立副本中运行 `bash native_embodied_brain_v4/phase7d/run_phase7d1.sh train`。该命令按依赖关系依次执行已验证的模块，不覆盖已有归档。新训练的全流程包括物理采集、视觉主干、等预算适配、三臂睡眠学习与再采集、原版 VLA 和共享世界模型、封存单一受体、正式评测与独立复演。复演要求同机同软件下的既有检查点输出一致，未对跨硬件重新训练作逐位承诺。

`check_alignment.py` 与 `stability.py` 是训练内分析工具。前者在已完成公共适配校准的训练样本上估计运动映射误差，后者用拟合的局部线性动力学检查动作漂移。二者均不计入正式通过率。

[完整数据解释](../../docs/V4_PHASE7D1_HANDOFF.md)
