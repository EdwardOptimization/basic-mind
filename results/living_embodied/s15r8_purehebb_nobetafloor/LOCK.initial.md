# S1.5-R8 首次仿真前预注册

仅在本目录写入。sources.sha256 是第一阶段输入，运行时为本项目 gpu_physics 环境、系统编译工具和字体。禁用历史数据。训练、选择、冻结并通过冠军门禁且 LOCK.md、frozen.sha256、champion.sha256 均落盘后，方从指定第二阶段路径读取 Hex12。任何诊断均不回写选择。首次物理仿真前锁定本设计及训练实现，原生选择前封存原生与分析代码。

## 唯一两因子

共同 R7 C SoftRoute-SelfEst-EqBus。8 微柱，11 维场，所有距离 logits 为 −βₖ‖f−centerₖ‖²，减最大值后全量 softmax，所有突触均有更新机会。无外部 v、三角特征、特权 pitch/roll、手写 0.35/0.2 评分、静态 g.damp、err_pred、硬 Top-2、静默冻结、ATP 税。物理和外部任务生成、评分类尺度与脑内分开。world.hpp 与 gpu_engine.py 字节不改，50 Hz 控制、200 Hz 物理、d->ctrl[i] = prev[i] * .68f，原生物理 FP64、观测动作接口 FP32。保留 R7 局部自估、等价传感总线、共享双态循环、中心 pull、调制与初始基因映射。

|臂|资格迹|β 和 σ|结构载荷|直接有效|
|---|---|---|---|---|
|A|NodePert|DynBetaFloor|70 / 280 B|66 / 264 B|
|B|PureHebb|DynBetaFloor|70 / 280 B|66 / 264 B|
|C|NodePert|NoBetaFloor|67 / 268 B|63 / 252 B|
|D|PureHebb|NoBetaFloor|67 / 268 B|63 / 252 B|

统一 72 FP32 槽，70、71 填零。b[52..55] 无编码，b[56..59] 对应 DNA[52..55]，其余 56..69 为 W、U、α、lr、γ。共同无直接作用 b[33,51,57,59] 对应 DNA[33,51,53,55]。C/D 再扣 b[48..50]，为配对保留随机抽样位置并在解码时屏蔽。状态成本不并入 DNA。

先读全部 25 个旧权重，取 pre=feat[j]（j=24 为本关节归一化 dq）。u=Σ w·pre，xi=adapt ? sigma·color : 0，out=tanh(m·u+xi)。B/D 每关节 out_ema 生为 0，post_fluct=out−out_ema，若 adapt 则 out_ema += g.rate·post_fluct。A/C 同步作无反馈观测以比较涨落。若 plastic，先 e=g.trace·e+lag，再写 lag=pre·xi (A/C) 或 pre·post_fluct (B/D)，最后 g.change(w,s1,s2,mod·p·e,ctx,j<16 ? 1 : g.bal) 加到对应状态。B/D 的 lag 禁用 xi。纯读冻结均线、权重、估值权重和其他慢变量。
gate(x)=(1+tanh x)/2，b=2 tanh(DNA/2)，ch(k)=gate(b[k]+b[k+1]r+b[k+2]mean_r)。A/B 初始 β=.18+1.64 gate(b46−.45)，adapt 时 βₖ += (.002+.056 gate(b48))·μₖ·(.18+3.9 gate(b49+b50·soft(smooth))−βₖ)，σ=.012+.203 ch(38)。C/D 始终共享 β=.18+3.9 gate(b46)，无锐化、无 target，σ=.215 ch(38)。非 adapt 四臂 σ=0。无加性下界不保证有限基因会恰好到 0。

## 冻结路径和门禁

RTX 5080、MuJoCo / mjwarp 4.2.0、Warp 1.20.1，calm_healthy_only=True，cone=0 Newton12 warn_overflow=0 双流单拍图。75 代 × (12288 Quad8 + 4096 Crawler6) × 180 s。共享 R7 抽样序、两重复每重复 128 镜像对共 256 对/臂/代，初始 W=1.25Q，PGPE 标准差 .35 线性到 .10，秩梯度 Adam lr=.08。仅 2U+2K，U 为直立秒比例加全程直立，K 为后半程 rho_cmd·V 均值，ATP 只记录。每臂每重复取 55/65/75 代更新后均值和 46..75 最优抽样。原生 cone=1 Newton12，8217..8224 × 4 温室场 × 330 s，1024 条生命，按均分最大取首，冠军 DNA 互异才封冠。
独立固定流 71234..71238，6/8/12 各 256 拍，GPU/C++ 最大动作差 <1e−4，每臂各 48 次关节/同标 IMU 置换 <1e−12，10 万次 change 奇对称与零漂移、y[0] 翻转、外部 v±1000 全状态差、纯读漂移均严格 0。B/D 核对固定 out 改 xi 及实际逐突触资格迹。A 对原版 R7 C 同 DNA 动作差严格 0。C 改 σ 与 β 后不可能普遍逐拍等于原版，另列原版实测差，要求 C 对仅代入指定两式的 R7 C 严格零差，另用共同零输出流对原版检验。单位 0.1×/10× 每组第 2 拍起相对 L2 <2%，首拍、全流另列。断路力矩所有子步严格 0，分组最慢控制 p99 <0.2 ms，不含物理。原生全重编译回放逐位一致，raw <30,000,000 B。
## 正式盲测

8101..8132 × Quad10 / Quad160 / QuadGain / Crawler40 / Hex170，330 s，20..40 s 风暴，60..300 s 损伤，300 s 修复。四臂和 A-NoPlastic、D-NoPlastic（60 s 起冻结突触全部状态和 w_V，adapt 继续），960 主生命，270 s 复制三份纯读共 2880 份。六向各 4 s、前进停驻反向各 4 s、航点 60 s 含中途修复。沿用 R7 命中与直立判据，航点全程直立且进展 ≥40 mm/s。诊断窗 [0,20)、[20,40)、[50,60)、[60,70)、[70,300)、[300,330)，记录 E_t、σ²、Σp²、β、|post_fluct|、|xi|、|Δw|、w_dq 与循环谱。训练探索报告群体 RMS σ 和当代优胜样本 RMS σ。盲测同时报告 RMS 和均值，wake_ratio=每种子五场平均伤后首10秒 σ²/伤前10秒 σ²。动噪比=平均 out²/平均 σ²。
唯一全局 Holm α=.05，按种子配对五场等权（Hex12 单场），32 对，双侧精确 Wilcoxon，去零、并列平均秩、枚举符号和分布。hit6, cos6, spin_cos, hold_err (mm/s), waypoint_pass, waypoint_mm_s, Hex12_pass, upright, K_obs_270, wake_ratio, sum_p2 × PureHebb=(B+D−A−C)/2、NoBetaFloor=(C+D−A−B)/2、交互=(D−C)−(B−A)、B−A、C−A、D−A、D−B、D−C、A−A_NoPlastic、D−D_NoPlastic，共 110 项。只推断本组冠军对环境的表现。最终 verify.py 与 sha256sum -c checksums.sha256 通过即停驻。
