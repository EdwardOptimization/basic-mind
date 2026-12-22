# S2-I1b 预注册 · 252 B 直接编码，268 B 结构载荷

本文件先于任何仿真。仅本地 RTX 5080，GPU MuJoCo Warp 4.2.0 / Warp 1.20.1，cone=0；原生 C++ MuJoCo 4.2.0 FP64 cone=1，均 Newton12、200 Hz 物理、50 Hz 控制，沿用 S2-I0 的传感及执行接口精度。只读白名单，绝不导入历史权重。demos.sha256 取自 S2-I0 清单两条原始 NPZ，唯一字段 s_other=[vx,vy,0.2*wz]，12/8 条各 500 帧，原始 Atlas 2.724052/2.642643 bits。
 
## 干预和选育

A/B 使用原版 self AGC，与 reference.hpp 的 arm 2 检验控制等价。C/D 每轴独立两侧零锚定，首帧 ms=x²，以后在 adapt 时加 .005(x²−ms)，R=symlog(x/(sqrt(ms)+1e-7))，rel=.2 Rs，f=.45 Ro，E=rms(Ro−Rs)。分支仅由实验条件决定。8 总线、8 柱、固定 beta、NodePert、无外部 v、无噪声下限，ATP=.70+col+40 remodel+12 dither 仅记账。
四臂全程同一按种子洗牌、拼接、符号增强的训练示范。沿用 instant 和 finish，每秒 z 是 [vx/.2,vy/.2,(.2*wz)/.8] 的 50 帧均值，模长上限 3。Atlas 仅用未做相对变换的直立 z。A/C 的核 exp(−||z−目标||²/.245)，B/D 的核 exp(−||zh−目标h||²/.35)，各自首秒 ms=||z||²，此后按 .05 更新，zh=z/(sqrt(ms)+.15)。rho 从零每秒以 .1 更新至直立乘核值，K 为后半程 rho V 均值。U=直立秒比例+全程直立指示。所有选亲和健康选优只用 2U+2K。
PGPE 从零代重建，PCG64(60000+r,61000+r)，共享 1.25Q 和镜像扰动。每代 4 场×4 臂×2 重复×256×2=16384 个 180 s 健康生命，75 代。每臂每重复取均值 55/65/75 和 46..75 最优个体，八选一。8217..8224 × 前四场健康各 330 s，共 1024，等权最高分，平局首个。先 LOCK.md 和 frozen.sha256，再通过冠军门并封 champion.sha256，之后才可复制 Hex12 并封 stage2.sha256。

## 工程门

沿用 S2-I0 fixture，6/8/12 通道各 256 帧连续训练库片段。零代及冠军 A/B 对未改 reference.hpp 的动作与控制状态逐字节差 0（旧 ATP 定义不属控制状态）。各臂 CPU/GPU 最大动作及 ATP 差零代 <1e-5、冠军 <1e-4，逐帧 ATP≥.70。各宽度×.1/10 共同缩放 imu、dq、自身、目标，按组记录特征和 E 的 Tick 0、全程和 Tick 1 起相对 L2，后者最大 <.02。仅教师缩放另检 f 和 E，C/D 同门，A/B 描述。零对零误差为 0。CPU/GPU 外部 v±1000 全状态差 0，48 次关节及 48 次等总线 IMU 置换各 <1e-12。每臂 100000 次奇对称、零漂、y0 翻转差 0。只读时 self、两侧 RMS、imu、velocity、center、beta、value、syn 不变。GPU 第 1/75 代哨兵及原生所有断轴每个物理步力矩严格为零。各阶段、组、场原生控制 p99 <.2 ms。工程门失败不得越门解封。

## 盲测与判据

8101..8132 × Quad10/Quad160/QuadGain/Crawler40/Hex170，330 s，60..300 s 损伤。A B C D 及 A/D 各 NoPlastic（60 s 起冻结突触和值，延续原版传感适应）、WrongDemo（错开四条并逐条倒放，按真目标打分）、HalfScale 和 DoubleScale（主生命及模仿克隆同时缩放输入与评分目标）。每个生命 270 s 克隆 4 个，只读无学习。模仿 80 s，先伤后修各 40 s，第 i 条取 (i+seed−8101)%8；每条两半各 16 次。另有 24 s 六向、60 s 路点（各半）、12 s 前停后，沿用原标准。
模仿每条 10 s，在目标模长>.15 的秒平均方向余弦，停顿仍计入误差。原始及相对误差均为秒级三维距离均值，相对量分母各为本次完整 80 s 模长 RMS+.15。全条直立、余弦≥.50 且原始误差≤.85 或相对误差≤.75 分别通过。八条等权。时间相关为全流逐轴 Pearson 均值，yaw 用 Fig8+Orbit。按形态、技能、半程分层。另列 Atlas V 和两种 K（按时间顺序累计，两核与选育同定义，主报后半均值，并列分段诊断）。wake_ratio=60..70 s 与 50..60 s 探索方差之比。
32 种子配对，五场等权，单形态指定项单场。10 项 imit_cos, imit_rel_err, imit_rel_pass, imit_pass, imit_yaw_cos, Crawler6_imit_cos, Hex12_imit_cos, Hex12_imit_rel_pass, waypoint_pass, spin_cos。12 对比 (C+D−(A+B))/2、(B+D−(A+C))/2、((D−C)−(B−A))/2、C−A、B−A、D−A、D−C、D−D_NoPlastic、D−D_WrongDemo、D_HalfScale−A_HalfScale、D_DoubleScale−A_DoubleScale、D_HalfScale−D。零差剔除，平均并列秩×2 整数 DP，双侧精确 Wilcoxon，全部 120 项一次 Holm α=.05。其余只描述。独立编译回放门、PGPE 与全量原生轨迹。raw 小于 35000000 字节。完成后停驻。

本次直接使用 S2-I1 的两条库文件与校验清单。相对 S2-I1，唯一实验改动为 C/D 的双侧 RMS 分母常数降至 1e-7，A/B 和其他传感仍用 1e-5。门槛保留原值。仅教师缩放与共同缩放均按原 256 帧测试流计算，启动段另外描述。yaw 指标沿用原分析中 Fig8 与 Orbit 的中心化偏航余弦。技能按原始下标每两条为一组。NoPlastic 从 60 s 起冻结至生命末尾。
2026-12-21T23:20:18Z
