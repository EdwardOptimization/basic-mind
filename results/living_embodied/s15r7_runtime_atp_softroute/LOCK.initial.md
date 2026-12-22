# S1.5-R7 首次仿真前预注册

仅本目录写入。阶段一只读指定 R6 源码、Quad8/Crawler6 XML、指定运行时及编译和字体依赖。全新随机种子初始化，不读任何历史成绩和权重。阶段二必须先有 LOCK.md、frozen.sha256、champion.sha256 并通过全部冠军断言，才可读入 Hex12 XML。不得据盲测改选。此次仅 R7，验收即停。

## 共同底座

原样 world.hpp、gpu_engine.py。控制 50 Hz，每拍 4 个物理子步，prev * .68f，原生 MuJoCo 4.2.0 FP64 + FP32 传感动作边界，训练 Warp FP32。R6 D SelfEst-EqBus 去掉 s_hat、err_pred、err_base、b_pred，ch(38)=gate(b[38]+b[39]*c.r+b[40]*mean)，gate(x)=(1+tanh(x))/2。每臂 70 FP32 = 280 B，宽 72，尾二恒零。按原序 g[0:52] 与 g[52:56] 映射 b[0:52] 与 b[56:60]，b=2 tanh(g/2)，保留父代未参与计算的槽位，不另造功能。56:60 为 W，60:66 为 U，66:68 为 alpha，68:70 为 lr_V=.002+.148 gate(2 tanh(g68/2)), gamma_V=.96 gate(2 tanh(g69/2))。W=2 tanh(g/2)，U=tanh(g/2)，alpha=.04+.94 gate(2 tanh(g/2))。

s_target=(.2 z_cmd0,.2 z_cmd1,.8 z_cmd2)，s_self=(y7,y8,y6)，原始感官同标。首拍 mu=s,var=0；适应时 d=s-mu，mu+=.0005d，var+=.005(d²-var)，q=sqrt(var)+1e-5，symlog(x)=sign(x)log(1+|x|)。f[0:3]=.45 symlog((s_target-mu)/q)，E=sqrt(mean(symlog((s_target-s_self)/q)²))，r_int=-E。其余 8 路 y[1,2,4..9] 与每关节速度一律 .20 symlog((s-mu)/q)，无特权槽位，零静态阻尼基因作用。11维场为三项目标和八路 IMU。零出生 w_V[8]，V_t=Σp_k w_Vk，delta=(r_int-baseline)+gamma_V(V_t-V_prev)，mod=tanh(b56 delta)，w_Vk+=lr_V p_k (soft(delta)-.001 w_Vk)，soft(x)=x/sqrt(1+x²)。不收外部 v、角度余弦正弦、ATP 或外部任务成绩。继承 R6 D 的基线、原型、beta 自适应、局部迹和 Gene::change。MicroRNN_2x2 共享 U 输入 [p_k,s_mean,s_rms]，保留共同抖动。读出为 16 个 p*h、8 个 IMU 和 c.dq，J=25。

## 正交设计与能耗

A HardTop2-NoATP，B HardTop2-RunATP，C SoftRoute-NoATP，D SoftRoute-RunATP。logit=-beta_k ||f-center_k||²。AB 仅最高二柱指数归一，同分索引小者优先，静默柱冻结 w,s1,s2,w_V,center,beta，迹和节律沿用父代。CD 全八柱 p_k=exp(logit_k-max)/Σexp(logit-max)，全柱读出、原型与价值按 p 更新，全部突触正常 change，零硬截断、零额外冻结或 ECM 规则。
逐拍只记账。h 取本拍更新值，u 为本拍 tanh 后动作，sigma 为实际探索尺度。
- atp_col=Σ sqrt(p_k(h_k0²+h_k1²)+1e-8)/8。以公式为准，静止下限 1e-4。
- atp_remodel=Σ|w_after-w_before|/(N*25)，只含运动突触，计实际写回差。
- atp_dither=Σ(sigma_i²+.05u_i²)/N。
- ATP_t=atp_col+150 atp_remodel+4 atp_dither。全生命逐拍均值，排除副本。无静态连线税。
- U=直立秒占比+全程直立指示，K=后半生命逐秒 rho*V 均值，rho 为命令成功指数滑动平均，V 为 R6 行为图谱体积。训练与选冠均用 2U+2K，BD 再减 .25 mean(ATP_t)。不预设可防站桩。

## 分流与判据

训练 RTX 5080，calm_healthy_only=True，cone=0 Newton12 warn_overflow=0 单拍 CUDA Graph 双流，75 代 × (12288 Quad8 + 4096 Crawler6)，每生命 180s。双重复共享跨臂 W=1.25Q 正交初值与镜像噪声，每臂每代共 256 镜像对（每重复 128 对、每候选 4 场 × 2 流）。PCG64 60000+r、61000+r，沿用 R6 主序列。sigma 线性 .35 至 .10，中心秩 Adam lr=.08。每重复候选为第55/65/75代更新后均值和第46至75代最高分样本，同分取先。原生 FP64 cone=1 Newton12，8217..8224 × 四温室场 × 330s，各臂8选1按32条平均分取最大（同分取先），要求四冠互异。
独立门禁种子 71234..71238，冠军重复相同流。6/8/12通道各256拍，GPU/C++ 最大动作差 <1e-4 且逐拍 ATP 差 <1e-5。每臂关节、同标 IMU 置换各48次动作误差 <1e-12，奇对称与零漂移10万次严格0，y0翻转及外部 v±1000 全状态差0。各宽3万拍单位 .1×、10×，IMU/dq/self/target/E 分组相对L2第二拍起 <.02，另列首拍及全流。AB逐拍稀疏与冻结，CD全柱归一（浮点误差原生 <1e-12，GPU <1e-6）。断路力矩每子步零。原生控制分组最慢 p99 <.2 ms，排除物理。重编译回放全部选择、盲测主生命与副本，逐位核验，计时除外。raw 小于30000000字节。

盲测 8101..8132 × Quad10/Quad160/QuadGain/Crawler40/Hex170 × ABCD 与 A-NoPlastic、D-NoPlastic，后两者自60s冻结运动突触及价值突触，原型继续适应。20–40s 风暴，60–300s 伤，300s修复。270s起独立只读副本六向各4s、停转序列前进/保持/后退各4s、60s航点含30s后修复。六向直立且误差≤.45为命中，保持误差用平均平动速率 mm/s，航点全程直立且净接近速度≥40 mm/s为过。主生命 ATP_total, atp_col, atp_remodel, atp_dither, sum_p2, p_max, beta_mean, E_t, sigma² 和 w_dq 按 [0,20),[20,40),[50,60),[60,70),[70,300),[300,330) 秒输出；另记循环谱。全生命含40–50秒。描述性信噪代理取动作均方/探索方差，非独立测得信噪比。
唯一 Holm 族 alpha=.05。按种子配对，五场等权（Hex 单场，wake_ratio 为跨场 60–70s sigma² 均值/50–60s 均值）。hit6,cos6,spin_cos,hold_err,waypoint_pass,waypoint_mm_s,Hex12_pass,upright,K_obs_270(第270秒rho V),wake_ratio,atp_total,sum_p2 × SoftRoute=(C+D-A-B)/2,RunATP=(B+D-A-C)/2,Interaction=(D-C)-(B-A),B-A,C-A,D-A,D-B,D-C,A-A_NoPlastic,D-D_NoPlastic。精确双侧配对 Wilcoxon，去零、中秩、符号分布动态规划，共120项。重点 D-C 全生命集中度升、总 ATP 降与适应期改写降，改写及代理仅描述，任务表现单列，不能外推演化重复间显著性。
Mon Dec 21 17:30:29 UTC 2026
