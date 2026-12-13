# D125 开发校准与重演

[固定网格与座次](intent/GRID.md)和[附加诊断范围](DIAGNOSTIC.md)已在 D124 封存前分别锁定。采样、主体、价格和亲本继承以 D123 与 D124 封存源码为准。开发环境每两拍独立结算，无六拍样本、资格链或暗栓。程序按创始簇索引，选择只用实得寿终盈余。相同席位、基因和世界进入全新身体，保留每个对手的反应。

## 重演方法

在封存目录只读核验 `sha256sum -c --quiet SHA256SUMS`。完整重演在新的空目录，复制 src、audit、intent、logs/diagnostic_start、DIAGNOSTIC.md、HOLDOUT.md、intent.sha256、diagnostic.sha256。D124 指向原归档。云端只通过已配置的 WG 使用授权的在线 A100。Python 需 NumPy，绘图另需 matplotlib。CUDA 与 C++17，g++ OpenMP。计算量大，抽查可按[见证实现](src/verify125.py)单独核对已有种子的原始输入和数组。元数据载有实际依赖版本。

```bash
cd "$WORK"
export OMP_NUM_THREADS=30 OMP_THREAD_LIMIT=30 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B src/prepare125.py . "$D124"
mkdir rtx
python -B -u src/calibration.py . local.json rtx
"$WG" bash src/ship_parts.sh src cloud.json a100 "$PWD/inputs"
python -B -u src/verify125.py . 0 16
python -B -u src/diagnose125.py .
python -B -u src/review125.py .
python -B -u audit/survey125.py . analysis
python -B -u src/package125.py .
```

1. 运行前校验 D124 文件清单、登记哈希、网格及世界字节哈希。行号为 [grid125.py](src/grid125.py) 中七维笛卡尔积的零基索引。每簇 32,768 行，每行 256 个世界、每世界 4 人，其中只有一个候选。其余三人固定，领取食物后四人都按自己的实收更新。
2. 两卡各自从头跑完同一批，处理簇的顺序反向。rtx/grid_XX.npz 与 a100/out 中同名文件的 receipts 是每行繁衍余量总刻度，focal 是每行 48 项逐生统计总计，blocks 和 subset 是每 256 行 × 全体 256 世界、以及前 8 世界四人完整数组的 SHA256。best 记录入选手工行 256 个四人局逐生细节，chart 是 4,096 个独立开发世界、8 个方案各自与相同对手的四人统计，按物理座次排列。座次由世界在簇内的序号 j 决定，候选落在 (floor(j/8) + j mod 8) mod 4，三名对手随后按顺序绕回。只有物理平局抽样使用座位。genes 与 [deployment.npy](deployment.npy) 保持交付顺序。
3. [独立核验](src/verify125.py)自行构造座次，在全部行的前 8 个世界及登记的完整批次上核对全部四人统计摘要，整份入选手工程序和独立开发场逐生独立复算。单独重演冠军不另计校准规模。两卡比较全部科学数组的形状、位宽和内容，忽略硬件计时。原始表格中供分数据以 64 刻度为 1 单位。
4. [附加诊断](src/diagnose125.py)使用各主体的副本，其他三人和席位保持不变。禁预演只把输出 4 钳为零。禁分支从出生钳住 6、7，两者不再允许休眠，因而无可唤醒或借用预测的同址休眠兄弟。禁凋亡从出生只钳住 10。恒开或恒闭只修改第 9 输出，其他输出字节未动。真实身体状态和反馈照常演进。抽取完整方案与 chart 一致，并在本机对诊断逐拍做紧凑 CUDA 与独立标量核验。诊断副本从未写进交付数组，机制读数未送入任何遴选。
5. [分析](audit/survey125.py)按原始正请求、抢空损失、受伤、基础代谢、维护、建设、查询、运动、负余额补正拆成精确可加的每生繁衍额差。末项是 max(E初−E末,0)，防止把负终值当成能传给下一代的负分。诊断下标 −1 表示全 16 簇总表。对手的当下反应和未来行动会随实得反馈而变，这些是完整干预效应，不能解释成单个权重的作用。升降方向按表中前者减后者。
6. [观察器打包](src/package125.py)使用实际两拍开发前八个世界、每个主组基因在其自身席位的历史。经独立 C++ 逐拍导出，匹配主 GPU 的相同四人局逐生统计。以压缩包重新解压、临时编译和逐字段自检为封存条件。


补充核验说明见 [TREND.md](audit/TREND.md)，固定两拍竞争重演命令为 `python -B -u audit/trends125.py . "$D124"`。合成小样本回归使用 `python -B -u audit/fixtures125.py`，不接触校准表分数。
