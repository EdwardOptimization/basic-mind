# L1f-Newborn 3A 开发归档锁

**STOP_PRE_GATE。** 这是开发结束后的复现记录。运行前写入的判据见 DESIGN.md，SHA-256 为 e8c625cbc58ff429bfa898e65c45439e1d9d04c83ff587a85f3c1174978bc3d3。M0、M1、M2 各自 A、B、C 全部未过。未锁定正式候选，未创建 raw/stream_dna.npz，未执行正式 16 × 5。无正式检验预注册或放行效力。

## 输入与时序

- 唯一历史输入为 quad_env.py 的逐字副本，SHA-256 为 ea45d91422cefb2437b71c59b9cf798cb4af82e05b5148f98ff9ae8f7321d13a。其余哈希见 checksums.sha256。
- 训练 1–6 排序，7–16 复测。开发 101–104 配对。完整生命仅 StreamDNA、Babble-Only、RandomDNA 三臂。环境种子决定航点序列，719000 + 种子决定三初相及逐拍八路创新。随机基因按标准差 0.65 的零均值正态独立抽样，随机源 47771 + 配置号。同配置所有生命共用同一份随机 DNA。
- 0–300 s 学爬，300、390 s 仰卧放置，480–720 s 不可逆双前膝失效。早窗 30 s，末窗 60 s。保持旧目标、关节角、上拍命令、时钟和全脑状态。按当前航向相对正姿滚转 π，躯干中心 z 为 0.050 m，速度和求解热启动清零，释放前 ncon 为 0。每拍 4 × 5 ms。损伤时前膝索引 1、3 的齿轮置零、关节阻尼设 10，命令副本沿用原环境约定。
- A 要求末速 ≥40 mm/s、全阶段捕获 ≥3、领先冻结 ≥20 mm/s。B 在首次 90 s 内连续 50 拍 up_z > 0.7，在第 50 拍记成功，成功 ≥2 且多于冻结。C 用训练复测完整肢体期均速增量 ≥5 mm/s 且开发末速、总捕获、首次翻身成功均严格超过随机。不得跨配置拼接。

## 脑与演化

- brain.cpp、interface.py 给出全部核函数与常数。3 种配置均用 72 输入 × 8 输出、三条局部迹、±3 权重安全限幅、双隐元非线性、8 路 OU 噪声及 tanh 输出。40 个共享 float32 参数，运行时双精度。前庭成对 ReLU、16 个泄漏状态及 1.35/2.55/4.10 Hz 感觉调频振子不含腿间相位模板。
- M0、M1、M2 的节律特征增益分别为 1.25、0.18、1.25，本体稀疏增益 0.7、3、0.7，探索范围宽度 1.12、1.12、2.7，起点 0.035。时间常数范围 0.85–27.85 控制拍。v = α speed ((1+up)/2)² + β (up−1) + γ Δup。α 分别为 1、0.65、1，β 为 0.05、0.05、0.18，γ 为 1.2、1.2、7。speed 用 m/s。每一配置终生固定。
- train.py 的基因随机源为 9218 + 配置号。训练质量和惯量 ±15%，摩擦 ±20%，极性翻转概率 0.18，另有出生轻倾、倒置或随机双损。原环境 step 重新设置 gear，reset 时随机 gear 不持续。几何不变。分数为 1000 × [早期均值(speed + 0.15(up−1)) + 0.22 × 损伤期同量均值 + 0.2 × (倒置后 peak_up + 1)]，未出现的挑战项为零。排序 20 + 5 秒，复测 35 + 5 秒。
- 每组 Gen 0 随机 24 个，后续 12 代各 32768 个 GPU 重组变异候选，RBF 核岭回归和不确定度、相似性惩罚选择 20 个，加 3 个未经筛选的变异与 1 个精英。CPU 每代评估 24 × 6 个环境，按排序面板均分选冠军，在另 10 个世界复测。选末代冠军进入开发。genomes 省略重复保留的精英，training 保留其成绩，champions 保留冠军序列。复测未回写选亲。

| 配置 | 末代基因 160 字节 SHA-256，小端 float32 | 归档 |
|---|---|---|
| M0 | f1adb5df6098df74523c4a2013e94b7d2870851bfbef3e2c1cd4c0f6cad8d361 | raw/evo0_archive.npz |
| M1 | 3c742d37f1776bf13a220d3a2ce4ec2395c06e01dc671985b7bfb83566bebf20 | raw/evo1_archive.npz |
| M2 | b53d38d16b42798bbc48c0a32891ee73469a16322512d985397d8c70968e83d2 | raw/evo2_archive.npz |

## 复现

本机 Python 3.12.12、MuJoCo 4.0.0、NumPy 2.4.3、SciPy 1.17.1、Matplotlib 3.10.8、g++ 13.3.0、PyTorch 2.11.0+cu130。核对归档在本目录运行 python3 -B verify.py 和 sha256sum -c checksums.sha256。前者退出 2 表示审计通过且科学预门未过，断言失败退出 1。复编逐字核对要求一致工具链。缓存不计入清单。

重建时应在本实验目录内另建空白副本，以免覆盖归档。复制源文件、构建脚本和物理副本，创建 raw、results、figures、.cache，导出 TMPDIR、XDG_CACHE_HOME、MPLCONFIGDIR、CUDA_CACHE_PATH 至副本的 .cache 下，限制 OPENBLAS_NUM_THREADS、OMP_NUM_THREADS、MKL_NUM_THREADS 为 1。执行 bash build.sh，然后按序执行 python3 -B 加下列入口。训练另设 CUBLAS_WORKSPACE_CONFIG=:4096:8。时延、墙钟和容器元数据可能变化。

1. probe.py
2. train.py 0 1 2，标准输出保存在 raw/training.log
3. lives.py 0 1 2，标准输出保存在 raw/dev.log
4. diagnostics.py
5. replay.py
6. analyze.py
7. plot.py
