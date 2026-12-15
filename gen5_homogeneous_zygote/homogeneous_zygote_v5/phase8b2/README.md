# Homogeneous zygote V5 · Phase 8B-2

从项目根目录运行只读复核。原始实验使用 Python 3.12、NumPy、g++ 13、OpenMP、OpenSSL、libclang、Playwright / Chromium 及 CUDA 13。复核只需 CPU，需已装这些离线依赖（除 CUDA），临时文件仅进系统临时目录。完整模式在本机逐代重演全部 37,748,736 次计分出生，耗时约二十多分钟。

```sh
python3 -B homogeneous_zygote_v5/phase8b2/recheck_8b2.py --readonly --full
```

## 阅读顺序

1. 先看 `docs/V5_PHASE8B2_HANDOFF.md` 和结果目录的 `EVAL_PLAN.md`、`SELECTION.md`、`DIAGNOSTICS.md`。`BOUNDARY.md` 记录扩展扫描之后的独立反证。
2. `base.hpp` 只含整数算术和外周类型。`world2d.hpp` 承担力学、能量、几何遮挡、扩散采样和有限食物。`sanity.cpp` 仅供台架，绝不链接到生产选育。`fixtures.py` 固定确认批次并校验世界散列。
3. `kernel.hpp` 不包含环境定义。每颗活胞使用相同的 `integrate`、`send`、`plastic` 和 `develop`。遗传信息为 80 个 int8。0–7 控制束传导，8–29 控制局部三因子更新、资格和调制，30–47 控制状态和门速，48–76 控制生命周期，77–79 混合外周读出。每个细胞执行全部算子。生物体通过 `tick` 接收匿名共位斑上的束、上一拍净通量与储备。编号只在物理外周解释。感官束没有可遗传的分模态权重表。
4. `match.hpp`、`cpu.cpp` 与 `batch.cu` 分别实现主机标量调度与 GPU 四席调度。通过 `evolve.py` 输出整代亲本与账本，`pedigree.py` 检查全部遗传抽取、全岛首末两代与共享岛，`extra_cpu.py` 检查剩余代次。`train_pair.py` 只在生产时调用，复核不会连接 Colab。
5. `seal.py`、`protocol.py` 与 `trial.cpp` 负责排他开封和逐拍复演。`ledger.bin` 的 NumPy 结构为 `protocol.REPORT`，`frames.bin` 的结构为 `protocol.MICRO`。按 `primary.json` 中 picks 的值递增读 19 条 768 拍实录。归档含真实逐拍摘要，不存每个个体每拍的冗余私池。`stats.py` 重算全族。`engineering.py` 提供精确整型趋势核查。`stress.cpp`、`supplement.py` 与 `confirm.py` 只能读已封存 DNA 和开发地址。
6. `overview.svg` 可直接查看。`MICROSCOPE.html` 离线内嵌所有图表和帧数据，建议使用支持 DecompressionStream 的近期 Chromium。`browser_audit.py` 检查实录索引、回放、手机布局和无外部访问。

生产文件均已设为只读。复核器读取同一工作区上游指纹，遇到公开仓 HEAD 变动会中止。源码和数据通过结果目录的 SHA256SUMS 从项目根目录定位。
