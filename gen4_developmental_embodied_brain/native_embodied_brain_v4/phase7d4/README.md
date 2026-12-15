# Native Embodied Brain V4 · Phase 7D-4

[交接与结论](../../docs/V4_PHASE7D4_HANDOFF.md) · [实验计划](../../results/native_embodied_brain_v4/phase7d4/EVAL_PLAN.md) · [接触历史查看器](../../results/native_embodied_brain_v4/phase7d4/contact_viewer.html)

## 复核入口

在包含已固定历史、公开仓副本和本地 Python 科学计算环境的工程根目录运行。用 `-B` 禁写字节码，保留断言。无需联网或访问云端。不要在封存树里重训或重开评测。

```bash
python -B native_embodied_brain_v4/phase7d4/recheck_7d4.py --readonly --full
```

复核先验清单、文件模式、冻结时序和权重，重算履历、配对统计、元选拔、实流回代与审计表格，再跑原九门、新九门及移植单测。它会在本机运行门禁工程夹具、感官闭环推演和存档轨迹上的动作重算。两次独立 MuJoCo 复演取实际保存的证据逐项核对。该命令不会另开一遍 100 世界，也不重复选育。动态延迟会随机器负载变化。

## 代码与数据边界

| 范围 | 入口 | 可见输入 |
|---|---|---|
| 真实交互 | `v4_7d4_brain_agent.py` | 感觉、刚发出的命令、本体内部状态、巩固好的参数 |
| 计费采集 | `collect.py`、`contact_tape.py`、`pack_contacts.py` | 封装的环境入口和单独的公开标量收据 |
| 感官预报 | `world_model.py`、`sensory.py` | 公开感官历史与动作，五成员接触模型及跨时段预测 |
| 风险读出 | `interoception.py` | 冻结感官量与训练域总回报，仅 0–33 组参与拟合 |
| 造梦与影子 | `planner.py`、`genome.py` | 首试公开轨迹、闭环向量控制器、统一风险函数 |
| 双卡外循环 | `meta_export.py` 到 `meta_worker.py` | 训练域张量，未传递引擎、真值及测试场 |
| 盲测及复演 | `run_phase7d4_benchmark.py`、`evaluation.py`、`audit_execution.py` | 只在评测封装里按世界对照、计分、保存摘要和被动旁听 |
| 事后分析 | `audit_results.py`、`transfer_diagnostics.py`、`readout_audit.py`、`evidence/` | 已固定的结果、实流与力见证。禁止反馈到拟合与决策 |

`FROZEN.json` 覆盖发令、训练、测试、评测和顶层工具。`evidence/` 内的事后分析、本文与交接文档另外由最终全量清单保护。`evidence/summarize.py` 的 `validate_tables` 可在内存重算报告底表。论文式推断只采用 `paired_holm.csv` 的两族预登记对比。每个 CSV 的单位、分母及局限见交接报告。

## 复现顺序记录

以下是归档的生成顺序，供核对依赖与顺序。所有正式物理评测都使用固定 16 线程。数据采集和形成检查点只在打开主评测前进行一次。原测试场种子不得拿去校准。

1. 先登记 `EVAL_PLAN.md`，用 `upstream.py` 固定上游。依次执行 `collect_common.sh`、`develop_all.sh`、`collect_contact.sh` 和 `pack_contacts`。真实回合数按 `exposures.csv`、`development_receipts.csv` 与全局账本核对。
2. `world_model` 先拟合纯感官动力学和摘要头，冻结后单独标定回报掉分。`validate_dream` 的 `--fitting-only` 看组内数据，默认报告第 34–39 组。`DEVELOPMENT_AMENDMENT.md` 记录在开发期看过这六组后的修订，`development_timeline.csv` 将早期指纹对应到原附件。严禁把两次查看当成两次独立验证。
3. `meta_export` 导出纯训练张量。`protocol` 在选育前固定分片，`launch_dual.sh` 通过已有资源锁并行运行。`meta_verify --stage` 对齐谱系，使用本地 `meta_worker.py --source` 汇总锦标赛，`meta_verify --write` 保存 32 字节获选程序。`validation_lock` 只作检查。`logs/dual.log`、`meta/*/device.json` 和 `meta/G3D.i8` 保留原始凭据。
4. `run_phase7d4_benchmark --freeze-only` 写入安全模型和冻结清单。`--primary --threads 16` 对主跑标记作排他创建。第二个独立进程用 `--load-models` 复演，第三个用 `audit_execution --load-models` 加只读子步观察。进程时间见 `logs/runs.log`。三个进程均重新从同一安全包装载。
5. 保存结束指纹，生成 `evidence.summarize` 的底表、同史重算与触觉审计，运行三套门禁。`SHA256SUMS` 使用工程根目录相对路径。最终清单之外的执行回执仅存于操作者终端，不向只读树追加文件。

## 阅读指引

- 先比较 `phase_comparisons.csv` 和 `paired_holm.csv`。再看 `two_attempts.csv` 与 `paired_persistence.csv`，防止只看二试掩盖首试破损或条件样本组成。
- `choice_deltas.csv` 只比较真实执行过的先验与最终方案。`risk_fixed_history.csv` 切换风险读出时保持历史不动。`event_lags.csv` 按力见证定位冲击，命令 t 造成的反弹只能在 t+1 看见。`timing_error.csv` 区分事前预测、事后提供新布局初态、事后提供实际发令。后两种没有用于选策。
- `transfer_diagnostics.json` 和 `damage_readout.json` 含同史读数变化与条件发令敏感度，`matched_cuts.csv` 才是对照真机理仿真的逐世界差异。`contact_viewer.html` 是可直接离线打开的小型交互图。
