# D117 · 只读复现

使用 Linux、小端主机、Python 3、NumPy 和 GNU coreutils。全量重放另需支持 C++17 和 OpenMP 的 g++，临时目录至少留 34 GiB 可用空间。正式结果由现有 `bm-cell-a100` 产生。以下复现只读本地记录，所有临时文件写到独立临时目录，运行结束自动清理，不调用 Colab 或启动其他实验。

## 入口

从项目根目录执行。第一条 Python 命令核对下载包、全部摘要，从紧凑轨迹复算指标，再从世界种子和动作独立推导全部物理后果、统计与判决。第二条还在空临时目录编译两代标量见证，重建 192 个完整轨迹块、核对原始落笔、逐实例追踪存留关联、穷举整数最优解与并列解。它需要相邻的 D113–D116 原始归档。两者均有相同的 6/14 行为结论。

```bash
cd results/fast_track/embodied_cell_evolution/development_d117_20261213_1512
sha256sum -c --quiet SHA256SUMS
python -B audit/verify.py
python -B audit/verify.py --full
```

[全量重放日志](logs/verify_full.txt)包含 48 个重建包的完成记录。纯算子测试也在 `--full` 中运行。本地预先执行过 [ASan 与 UBSan](smoke/sanitize.log)。[原始 48 份设备结果](fields/)和[独立标量摘要](reference/)分开放置。下载包中的实际工作日志见 [worker.log](development_d117_20261213_1512_a100_1797146608/worker.log)。

## 冻结和核对顺序

1. [预登记](PROTOCOL.md)在本地时间 15:15:22 记录，摘要 `8688908cd9132dd3a902074e7208e64bdd22648488a3d9a531d9bc75267e9424`。登记日志末两行分别是当时归档源目录和正式结果目录中的文件数，均为零。[时间与摘要](logs/registration.txt)是本地证据，没有第三方盲法。
2. 冻结前只用合成接触与任意后果测试。15:23:22 将 [设计](design.json)、[源码](src/)与[评分程序](src/score.py)写入 [提交清单](prepared.sha256)。设计摘要 `6331c0bb8ca7224c37a1f5336cf4fad8e6db47da9c62573ae1aa78a6d27e733c`。源代码中的 `colab117.sh` 是本次提交的历史入口，离线复现无需执行。
3. 通过 `with-gpu` 串行复用已有 A100。[传输记录](logs/cloud.txt)包含设备选择与远端输出压缩包 SHA256。原始代码、原始请求、压缩包和解包结果都保留。A100 与独立标量在同一工作进程中对每块 80 项计数和 32 字段轨迹逐元素比较，发生任何差异就不会产生通过记录。主机再次核对全部块摘要、紧凑轨迹与详细样本。没有为本次任务分配、重启或释放任何会话。
4. [第二套物理和统计计算](audit/independent.py)不导入主程序。它逐步核实路径、钥匙、损伤和转折，独立计算 2,105,344 个窗口及全程数值和所有统计判决。额外的解释性诊断使用[追踪程序](audit/lineage.cc)、[穷举器](audit/optimality.cc)和[取整分析](audit/rounding.cc)。校准与正式输入分别记录，统计推断不将旧面板与新面板合并。
5. [离线复核勘误](audit/notes/README.md)保留一次过强的诊断断言及后续并列解核对。冻结的控制器、世界、比较、计分和阈值没有改动。全量重放在空目录重新生成全部诊断，逐数组比较。主程序和复核程序都不会主动开启任何后续研究。

[预算和字段](DATA.md) · [正式判决](REPORT.md) · [启动前各档案](logs/lineage_before.txt) · [结项时各档案](logs/lineage_after.txt)
