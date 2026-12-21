# E5.2 复核入口

在本目录运行 `./verify.py`。脚本会进入指定的 gpu_physics 环境，调用本机 Miniforge PyTorch 和 CUDA 13 库。用 `sha256sum -c --quiet checksums.sha256` 可以仅查文件。全量复核需本机支持 AVX-512、28 线程、RTX 5080 和白名单输入。复核只把临时结果写到本目录，原样保留封存产物。图和中文结论见 REPORT.md。

- LOCK.md、initial.sha256 是首份预注册与输入快照。inputs.sha256 固定已读历史代码、底座和物理库。world、meta、deploy、qualified、zero、frozen 等同名哈希文件对应各阶段边界。
- sample.cpp、sample.py 和 world.py 通过内存管道计算真实转移、每条轨迹的哈希和留出精度。原始逐拍矩阵不存盘。meta.py 使用 CUDA Graph 的 32 步窗口，rule.py 与 core_2b.hpp 约定参数布局。原始 DNA 读取 `np.load(path)['dna']`，前 21 项固定，接着 528 项突触、101 项头、最后 12 项校准量。部署用 float32 数组字节数，容器开销不计。
- stage.cpp 把两个身体编入同一个 stage.so，engine.hpp 复用 E5.0 World 与 E3 Brain。run.py 生成外生流并调库。calibrate.py 保存每代候选及物理摘要，断点按完全相同的候选复用。训练的 270–300 秒是原位撤噪，验证的探针从母体克隆，主生命始终在线。
- results/zero.csv 和 validation.csv 存全部原生 30 秒分段，配套 timing 表按生命记录 p99。sum_v 除 1.5 为 mm/s。first_ms 为相对该段首个开门拍起点，fall_ms 为首个失去直立的控制拍末端，缺失记 −1。last_ms 为该段最后一次活动拍结束，无活动记 0。per_seed、probes、groups、curves 和 paired 是统计明细。PZ 为各生命 P 与 Z 的速度差。T=240 表示删失。
- 审计独立于 analyze.py。audit_gpu.py 重新采集并核验轨迹及代理 R²，unit.py 与 sequence.py 覆盖单拍和连续步，audit_cal.py 复算全部配对候选、排名与校准落点。verify.py 原生回放每臂各场 3201 的母体和所有克隆，用卷积及精确二项检验独立核查统计。计时取原测值，回放不要求墙钟时间相等。
- 训练前运行环境的三次异常保存在 env_preflight、nvrtc_preflight、shape_preflight 日志。先导出物理 Python 路径，再显式采用随 PyTorch 安装的 CUDA 13.0 运行库，最后为随机雅可比矩阵的批次掩码补齐一维。均在对应优化器首步之前修复。规则、种子、判据未改。

## 从源码重建的顺序

以下仅记录生成顺序。当前目录已有封存结果，复核使用上面的只读入口。完整重训练会消耗计算预算，且 GPU 优化的跨版本逐位复现没有保证。原生验证以导出的冻结权重为准。

1. 载入 env.sh，执行 `bash build.sh sample`，记录 world.sha256，用 `"$G" -B world.py` 完成代理拟合。输入和输出留在本目录。
2. 载入 cuda.sh，记录 meta.sha256，用 `"$G" -B meta.py` 训练，`"$P" -B progress.py` 聚合训练曲线。
3. `bash native.sh` 编译，`bash proceed.sh` 先对齐并做单生命延迟测试，再评估零样本、配对校准、复测对齐与余下五臂。
4. `"$P" -B finish.py` 运行统计、检查重复触发条件、生成图和审计初稿。报告完成后用 manifest.sh 生成总清单，再执行 verify.py。总清单排除自身、运行时缓存和临时文件。
