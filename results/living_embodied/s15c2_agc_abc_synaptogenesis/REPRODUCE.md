# 复核说明

工作目录为本文件所在目录。仅用本地 CPU。保持同一层级的两个训练 XML、盲考 XML、B2 的 infant.hpp 及 build.sh 指向的 MuJoCo 4.2.0 安装。使用 Python 3.12、NumPy、SciPy、Matplotlib、GCC、OpenMP、OpenSSL 和 Noto Serif CJK SC。tmp 仅放本层缓存、编译产物和运行日志。

## 验收已完成的实验

运行 `python3 -B verify.py`。先核验交付清单与分阶段签名，独立临时目录重编译，核查合成中心、数学测试、全训练记录和优化器更新，再重跑全部终选、开发与盲考，最后重算统计和复查文件。成功返回 0，失败返回 1。训练的 153600 条生命通过存档的各场分量和随机流复算，验收不额外启动全训练。耗时只检验阈值，不要求纳秒级数值复现。开发及正式回放比对逐生命轨迹摘要、CSV、结构和起跑线数据。

## 从头执行的顺序

本次已完成的目录不可原地重跑训练。若将来另行授权复现实验，在相同层级的空目录放入源文件、两个编译脚本、LOCK.initial.md 和 initial.sha256，建立空的 tmp、raw、results、figures。先按 build.sh 同等编译参数编译 synthetic.cpp 至 tmp/synth，运行后将标准输出存为 results/synthetic.txt，再做以下步骤。新运行的时间、签名和报告应由该次运行生成。

1. `sha256sum -c initial.sha256 && python3 -B train.py`。六次演化及三臂终选后生成 training.sha256、LOCK.md 与 frozen.sha256。
2. `sha256sum exam.cpp exam.py analysis.py structure.py probe.cpp reference.cpp ../s15b2_formal_infant_streamdna/infant.hpp build_exam.sh > exam.sha256`。启动 `python3 -B exam.py`。脚本先检查三臂冻结，再跑开发并签名。随后才访问 Hex12 XML，签 blind_input.sha256 并跑盲考。
3. `python3 -B analysis.py && python3 -B structure.py && python3 -B channel_summary.py`。汇总和制表。首次复核用 `python3 -B verify.py --record` 写入 audit.json。再用 `python3 -B figure.py` 生成六面板图。完成人工研究报告后运行 `bash seal.sh`，创建最终校验清单并再次独立验收。

## 数据字典

- training{arm_id}_{rep}.npz 的 c 为 200×128×10，每组32候选按前膝、后膝、低增益、爬行40依次排列。最后一维依次是健康、风暴、适应、纯读、修复速度，60秒直立、持续存活比例、全程直立、通过和力矩断言次数。selection{A,B,C}.npz 同顺序，每候选4场×8种子。速度均为 mm/s。
- dev / blind 的 structural.npz 按场分键，每个数组为种子×30秒快照×36特征×8统计量。依次是活跃通道数、门值和、绝对有效权重和、上个30秒新生事件、修剪事件、至今曾开通道数、60秒起连续未关数、270秒起连续未关数。事件按每拍门跨零计，包括重开。ABA 保留到510秒。
- sensors.npz 中按场分键的数组是种子×快照×通道的 uint64 位集，位 j 表示第 j 个连接当时活跃。其余键为臂_通道数_种子，存前250拍的原始与适应后两行均方。agc_rms.csv 先等权汇总均方再开根。retention_330.csv 逐身体列出至330秒同一槽位的曾开、末态和连续留存。sprout_events.csv 按场统计整条生命。synapse_xray.csv 按身体和快照给出频率及每通道平均事件数。ABA 单独列出。
- paired_holm.csv 的 wins、losses 取自通过数差，连续值检验的方向看 mean_delta、median_delta。cluster 记录同一颗种子的四场计数及均速。core 将四场展开，存在组内相关性。汇总性推断优先用 cluster。ABA 的连续终点是三探针最低速度。storm 为 Crawler6 风暴，阈值80。
