# V5 · 9B

在工作区根目录用 python3 -B homogeneous_zygote_v5/phase9b/recheck_9b.py --readonly --full 离线复核。需要 Python 3.12、NumPy、Clang 的 Python 绑定及 libclang、G++ 13、OpenMP、ASan 和 UBSan。复核仅在临时目录编译。直接运行训练或开封入口不属于复核。

- pin.py 固定工作区与公开仓。外部考场目录不在遍历范围。
- derive.py、kernel.hpp、world2d.hpp、match.hpp、ast_gate.py 定义生物体、物理和结构限制。parity.cpp 与 engineering.py 分别比对历史标量核和绑权对照。
- fixtures.py、protocol.py、evolve.py、pedigree.py 对应开发、选育锁、逐代选择和决选核验。
- benchmark.py、design.py、trial.cpp、stats.py、inference.py 对应冠军锁、单次二维开封、实流、预登记统计。analysis.py 和 overview.py 只从主跑账本派生诊断与图，不参与选择。
- seal.py 将源码、报告和结果列入一张根目录相对路径的清单。离线复核比对两个既有复演收据，重新编译并复算全张二维矩阵、三端私池的独立标量指纹、选择谱系与全部统计。无需 Colab，不重新发起双卡训练。工程 PASS 与二维科学合取独立。
