# Living Cerebellum 3D · M2

先读 [LOCK.md](LOCK.md)、[REPORT.md](REPORT.md) 和 [核验程序](verify.py)。所有命令在本目录使用 python3 -B，设置 OPENBLAS_NUM_THREADS=1、TMPDIR=$PWD、CUDA_CACHE_PATH=$PWD/.cuda、MPLCONFIGDIR=$PWD/.mpl。M1 作为相邻的只读输入。禁止用本次数据改参数后重跑正式批。

## 追溯

- soup_3d_m2.py 继承 M1 Body，仅修正初始位置。l1.py 取 M1 网络、反射、Causal 与节点 CEM，移除异构对照分支，按批切片控制更新范围，CEM 前瞻用 CUDA Graph 重放。claiming_3d.py 处理盲观测，symcortex_3d.py 实现频率时间反演与岭选择。
- Dev 记录以 dev、test、pilot、sync、low、reg、pace、small 开头，包含不同版本的探索记录。选用链 low、多足 pace，变体差异见 LOCK。freeze.py 生成一次性锁定文件。run_m2.py formal 的首次记录在 formal.log，resume.py 只取尚无落盘文件的批次，resume.log 保留 M1 拦截信息。recover.py 仅用于已复现硬停的批次，记录失败行以便其余行完成。预先冻结文件未修改。
- raw/ 每文件为一个种子和形态，按 labels 顺序排列。S 和 R 是乱动期打乱后的观测和姿态。S 的前 13 列沿用 M1，随后为垂速与世界角速度除以 10（垂速不缩放）。U 是壳后命令，idx 给传感器到物理下标，p 和 sign 给真通道和极性，P 和 L 给推断结果。K、C、A 为两种推断图及真图。
- X 是含行走起点的毫米质心坐标。trace 最后一维依次为壳后指令、拍末红线、更新后 α 和拍末角度。motors 为物理顺序命令，root_up 为根局部竖轴的世界 Z 分量。depth 为每条轨迹从乱动开始的最大采样压入（米）。hashes 为 I/F 两种图联合字节摘要，anchor 为翻转前 F 快状态摘要。hit 为受伤传感器下标。所有下标从 0 起，failure_*.json 中 invalid_from 是从 1 起的拍号，X[invalid_from:]、trace[invalid_from-1:] 等失败行后缀是无效占位，严禁用于终点。失败值保留在 JSON 中。
- 只读复核用 python3 -B verify.py。它重放全部物理、核验快状态摘要，重算统计。物理门超限时返回 2。audit.py、analysis.py、report.py、plot.py 分别生成审计、表格、中文报告和图。per_seed.csv 中 nonpositive 是 12 具内非正净移数，summary.csv 为种子均值，报告另列总具数。red 在伤臂仅取受伤节点，其他臂取全部节点。
