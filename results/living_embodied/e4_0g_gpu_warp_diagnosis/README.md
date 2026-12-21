# E4.0g 证据索引

[结论](REPORT.md) · [预注册](LOCK.md) · [完整指标](results/summary.json) · [独立审计](results/audit.json)

在本目录用指定环境只读复核，无需 GPU，也不执行物理。CPU 限制由 env.sh 统一设置。

```bash
source env.sh
"$P" -B verify.py
sha256sum -c checksums.sha256
```

verify.py 默认检查本次交付清单、锁及外部输入，重新计算各项指标。仅生成交付时使用 --seal 写清单。核验需要同级白名单目录。不要用重新运行的 GPU 批次覆盖本次证据，默认 Warp 配置的并发结果并不逐位稳定。图和报告可由 figure.py、report.py 从已存数据生成。分析顺序为 analyze.py、figure.py、report.py。运行环境用 MuJoCo 4.2.0、MuJoCo Warp 4.2.0、Warp 1.20.1、Python 3.12 和 sm_120。所有源码以本目录为工作目录。

## results 布局

- 形态后缀 6 为 Crawler6，8 为 Quad8。inputs{n}.npz 的 ctrl_force 是 (2,1500,n+3) 的 FP32 数组，依次是健康、断膝。每行按顺序存 n 个实际控制量和 3 个世界坐标系外力分量，躯干其余力矩及其他刚体的力均为零。
- cpp{n}.npy 形状 (2,6000,7n+41)，double。末轴从左到右为 ctrl[n]、force[3]、步前 qpos[n+7]、qvel[n+6]、qacc_warmstart[n+6]、目标[2]、步后 qpos[n+7]、qvel[n+6]、执行器广义力矩的关节分量[n]、根子树质心 z、ncon、nefc、solver_niter。接触、力矩和质心为此次动力学求值缓存，位置速度为积分后值。
- {orig,tol,contact,jac}{n}.npy 是 (6,6000,3n+18) 的设备记录。依次为原始、仅收紧容差、仅加倍接触池、仅加倍约束容量。世界 0/1 为连续回放健康/断膝，2/3 为初始高度增 1 ULP，4/5 为每次从相同 C++ 前态和热启动回填。末轴同上从步后 qpos 开始，另附该子步共享接触池占用。config{n}.json 保存设备设置和计时。
- open.csv.xz 解压即逐步 CSV。checkpoints.csv 保留两端逐通道力矩数组。角度单位度，速度单位 mm/s，速度差为 Warp 减 C++，带 abs 的列为绝对差。子步编号从 1 开始。duplicates.csv 中 err 为同组首个副本对 CPU，spread 是组内相对首副本的最大绝对差，unique 是不同状态数。
- {Baseline,Fixed,Multi,Shoot,Combo,Det,OrdFixed,OrdMulti,OrdShoot,OrdCombo}{n}.npz 的 r 为 (32,粒数,22) 逐生命实测，fields 对应 E4.0 同名列，cfg 是掩码、质量和摩擦倍率。配套 JSON 内 seconds 为扣除外部检查的墙时，throughput 与 inclusive 单位均为生命/s。resets 各行依次是拍号、保留字段摘要、旧目标游标最小值和最大值。Ord 前缀为约束排序，Det 为确定性选项全开。
- E4.0 输入路径与校验值见 inputs.sha256。历史 WarpLong 仅作对照，CPU Long 为唯一排名真值。控制器按 build.sh 编译，setup_data.py 仅加载 sim 数据生成片段，不加载原多线程 native 库。cpu.sh 和 record.cpp 只用于短参考。openloop.py、align.py 记录及比较逐子步。closed.py 运行主批次。duplicate.py 与 ordered.py 分别是复现性诊断和控制约束行顺序的验证。原始暂存数组在 tmp 下生成并复制到 results，交付无须保留编译缓存。
