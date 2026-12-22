# S2-I2 初始预注册

仅本机 RTX 5080。A/B 为固定八列高斯，C/D 为 0 出生幂律招募，训练和健康选冠上限 16。A/C 皮层 tau=1，B/D tau=p，反射恒用 bal。四臂都用 I1b D 双 RMS 与 RelK，唯一新增基因为 C/D 的 theta，取 extra 第三抽，71 零填充。直接/结构载荷分别为 252/268 与 256/272 字节，保存用 72 个 float32 槽。ATP、探针、诊断均不入选。每列耗费固定除以 8，remodel 按 n(2M+9)，remodel_total 仅除 n。

示范采用 demos.sha256 两份原件。训练从零用 PCG64(60000+r,61000+r)，75 代，每代 16384 世界，180 秒，50 Hz 控制，200 Hz 物理，Newton12 cone 0。每臂两重复，256 个镜像候选，四健康场地各两条流。每重复留 55/65/75 代更新后均值与 46–75 最佳抽样。健康选冠用原生 4.2.0 FP64 Newton12 cone 1，8217–8224 × 四场 × 330 秒，逐臂八选一，平分取首。训练与选冠同用 2U+2K_rel，U 为直立比例加全程直立指示，K 为后半程 rho_rel V。四冠写入 LOCK.md 和 frozen.sha256，通过冠军门检封存 champion.sha256 后方可读取及封存 Hex12。

## 硬门检
Gen0 与冠军均用 6/8/12 通道 × 连续示范 256 拍，A/B 容量 8，C/D 逐一 8/16/32。A 对未改 I1b D 动作与控制状态差为 0。GPU 对原生动作与 ATP 最大绝对差分别小于 1e-5、1e-4，每拍 active 完全一致，总 ATP ≥ 0.70。联合和仅教师缩放 0.1/10 倍，首拍后各传感组相对 L2 小于 2%。外部 v±1000 双端全状态零差。48 次关节、48 次等总线置换误差各小于 1e-12。每臂十万次奇对称、零漂移、y0 翻转零差。B/D 用既有非零突触和精确零概率测三状态零漂移，D 相同状态等权分配下检查三容量每关节总重塑差小于 1e-12，真实轨迹另报。未招募列全零。纯读禁止更新招募、统计量、中心、beta、value 与突触。第 1/75 代哨兵和原生全程断关节执行器力矩零，原生各组各场各段 p99 小于 0.2 ms。

## 盲测与统计
8101–8132 × Quad10、Quad160、QuadGain、Crawler40、Hex170。A B C D C-M8 C-M32 D-M8 D-M32 A-NoPlastic B-NoPlastic D-NoPlastic D-WrongDemo D-DoubleScale。零重训，NoPlastic 自 60 秒冻结突触和价值，适应继续。错示范错移四片且倒放，评分用真示范。双倍教师按双倍目标评分。270 秒分出四个纯读克隆。模仿 80 秒，按种子偏移轮转八片，前后各四片，另有六方向、航点和前停后。沿用 I1b 评分。early_K_rel 为 [60,160) 秒 rho_rel V，active 取整秒结束，frac_over_16 按生命末超过 16 的比例，sum_p2 和重塑取全生命，wake_ratio 为伤后十秒 sigma² 均值除伤前十秒。每种子等权五场，分体型另报。
单个双侧精确 Wilcoxon 家族，去零、并列平均秩、枚举符号分布，Holm 全局 130 项 α=0.05。指标顺序 imit_cos、imit_rel_err、imit_rel_pass、imit_yaw_cos、early_K_rel、Crawler6_imit_cos、Hex12_imit_cos、Hex12_imit_rel_pass、waypoint_pass、sum_p2。
对比依次为 (B+D-A-C)/2、(C+D-A-B)/2、((D-C)-(B-A))/2、B-A、D-C、D-A、B减自身冻结、D减自身冻结、D减错示范、D32-D8、D32-D、C32-C8、(D32-D8)-(C32-C8)。其他差异仅描述。工程通过不预设科学效果。
Tue Dec 22 00:51:43 UTC 2026
