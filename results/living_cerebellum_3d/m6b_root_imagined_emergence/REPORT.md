# M6b ｜ 躯干质心预测与零波形动作

正式种子 31–35 共通过 0/4 项。Snake6 全程闭合均速 +0.853186 mm/s。多足机倒置与推进分别判定，M6 仅作历史参照。

|判据|裁决|证据|
|---|---|---|
|0 长程预测|未通过|十步显著胜 RLS 1/4，反根差 0，17,934 个 FP32 参数|
|1 跨体动作|未通过|正向 4/4，同时胜随机和静立 0/4，胜 RLS 0/4|
|2 直立与推进|未通过|≥15 mm/s 有 1/4，多足机倒置 <15% 有 3/3|
|3 伤后重规划|未通过|反相红线显著下降 2/4 对，速度至少胜一对照 0/2 体|

四体倒置都比 M6 少，但 Hex12 速度也下降，Quad8 甚至低于静立。Snake6 从负转正只描述样本均值，尚无显著导航优势。10 步仅 Snake6 显著优于 RLS，20 步另有 Alien5。多足机两个时距均未胜过零速度预测，长程漂移仍是限制。

反相后，Quad8 只显著胜 Frozen 的红线率，Alien5 只显著胜 Static。两体末段都远离目标。麻痹下所有速度、红线比较均未显著胜出，Alien5 红线率还高于 Frozen。不能把部分保护效果解读为恢复行走。

## 预测与导航

| machine   |   h |     root |     rls |
|:----------|----:|---------:|--------:|
| Alien5    |  10 | 1.34431  | 2.13527 |
| Alien5    |  20 | 1.51586  | 2.96162 |
| Hex12     |  10 | 1.6487   | 1.80872 |
| Hex12     |  20 | 1.83806  | 2.52656 |
| Quad8     |  10 | 1.26691  | 1.805   |
| Quad8     |  20 | 1.437    | 2.37275 |
| Snake6    |  10 | 0.977295 | 1.74856 |
| Snake6    |  20 | 1.04253  | 2.10316 |

NRMSE 按躯干局部三维速度误差总范数除以真值总范数，1 对应全零预测。即使低于 RLS，超过 1 仍表明绝对误差大。每种子每体另取 12 具随机激励，每具 15 个预测起点，仅 RLS 在起点前在线更新。

| machine   |        M6 |       M6b |   M6_inv_pct |   M6b_inv_pct |
|:----------|----------:|----------:|-------------:|--------------:|
| Snake6    | -14.162   |  0.853186 |      42.7472 |     0.261111  |
| Quad8     |   1.90922 |  2.9183   |      36.7389 |     1.03333   |
| Hex12     |  24.4798  | 15.2387   |      27.6556 |     0.0972222 |
| Alien5    |   6.61155 |  1.07322  |      42.7083 |     2.90278   |

速度为整机质心到固定目标距离的净减少量除时长，单位 mm/s。倒置按躯干 Rzz≤0 计。静立也可能因落地与被动松弛获得正分。节点 0 的局部速度由 MuJoCo 躯干质心世界速度投影得到，规划不再奖励肢体均速。躯干仍可相对整机质心摆动，网络没有显式动量约束。图结构、训练、动作幅度、采样与惩罚同时改变，无法分离各因素的因果贡献。Dev 两种视界详见 LOCK.md。

## 全臂均值与创伤

| test   | machine   | arm                  |      speed |         red |    inverted |   peak_mm |
|:-------|:----------|:---------------------|-----------:|------------:|------------:|----------:|
| A      | Alien5    | Imagined-Root-Full   |  1.07322   | 0.00448889  | 0.0290278   |  10.8878  |
| A      | Alien5    | Online-RLS-Root      |  2.35079   | 0.0134167   | 0.100639    |   9.11965 |
| A      | Alien5    | Random-Spline-Reflex |  2.51279   | 0.0385444   | 0.280306    |  14.7659  |
| A      | Alien5    | Zero-Action-Stand    | -0.777574  | 0.00133333  | 0           |   3.44303 |
| A      | Hex12     | Imagined-Root-Full   | 15.2387    | 0.00272917  | 0.000972222 |  10.8056  |
| A      | Hex12     | Online-RLS-Root      |  8.64818   | 0.00312731  | 0.004       |  10.7189  |
| A      | Hex12     | Random-Spline-Reflex |  4.73393   | 0.0137523   | 0.269222    |  14.608   |
| A      | Hex12     | Zero-Action-Stand    |  8.37523   | 0.000157407 | 0           |   3.49166 |
| A      | Quad8     | Imagined-Root-Full   |  2.9183    | 0.00303819  | 0.0103333   |  11.0755  |
| A      | Quad8     | Online-RLS-Root      |  4.31294   | 0.00615972  | 0.00469444  |  10.4211  |
| A      | Quad8     | Random-Spline-Reflex | -3.84868   | 0.019375    | 0.0904722   |  10.8969  |
| A      | Quad8     | Zero-Action-Stand    |  8.16963   | 0.000236111 | 0           |   3.15635 |
| A      | Snake6    | Imagined-Root-Full   |  0.853186  | 0.000356481 | 0.00261111  |   8.66073 |
| A      | Snake6    | Online-RLS-Root      | -2.49723   | 0.00302315  | 0.3205      |  11.3496  |
| A      | Snake6    | Random-Spline-Reflex | -4.863     | 0.00580556  | 0.473444    |  13.6055  |
| A      | Snake6    | Zero-Action-Stand    | -0.0669202 | 6.01852e-05 | 0           |   4.50177 |
| flip   | Alien5    | Frozen-Causal-Root   | -3.73782   | 0.833167    | 0.0889167   |   6.89674 |
| flip   | Alien5    | Imagined-Root-Full   | -4.85013   | 0.613417    | 0.0425833   |   8.26708 |
| flip   | Alien5    | StaticPrior-Root     | -1.12116   | 0.940417    | 0.00541667  |   6.89842 |
| flip   | Quad8     | Frozen-Causal-Root   | -0.642585  | 0.509917    | 0.0515      |  14.3703  |
| flip   | Quad8     | Imagined-Root-Full   | -2.35092   | 0.234583    | 0.031       |  10.4881  |
| flip   | Quad8     | StaticPrior-Root     | -2.7801    | 0.540917    | 0           |   8.97578 |
| lock   | Alien5    | Frozen-Causal-Root   | -3.1718    | 0.04175     | 0.0731667   |   8.34554 |
| lock   | Alien5    | Imagined-Root-Full   | -1.07726   | 0.11675     | 0.0616667   |   9.44593 |
| lock   | Alien5    | StaticPrior-Root     | -2.35616   | 0.147917    | 0           |   4.6943  |
| lock   | Quad8     | Frozen-Causal-Root   | -0.533779  | 0.002       | 0.0128333   |  10.1965  |
| lock   | Quad8     | Imagined-Root-Full   | -2.16741   | 0.00025     | 0.0195      |  10.1965  |
| lock   | Quad8     | StaticPrior-Root     |  1.39996   | 0.000833333 | 0           |   8.97578 |

A 为 12 s 全程，红线统计全部驱动节点。flip 反相与 lock 麻痹均在 6 s 施加，表中速度、受伤节点红线和倒置取 10–14 s，比例为 0–1，压入取全程最大值。受伤节点从 Full 伤前命令 RMS 上半区抽取。只有 Full 和 Frozen 伤前字节一致，Static 从开始不更新。观测含带符号力矩代理，不能外推为无力矩感知。红线下降也可能来自减小动作，需结合速度判断。

## 配对检验

每体每种子先平均 12 具，五个独立种子双侧配对 t，df=4。差值为 Full（开环为冻结网络）减对照，lo、hi 为未校正 95% CI。全局 36 项 Holm，速度正差、误差及红线负差且校正 p<0.05 才记胜。表格按六位有效数字展示，原值见 CSV。

| test    | machine   | control              | metric   |         diff |           lo |           hi |           p |        holm | win   |
|:--------|:----------|:---------------------|:---------|-------------:|-------------:|-------------:|------------:|------------:|:------|
| NRMSE10 | Snake6    | Online-RLS-Root      | error    | -0.771263    |  -0.822243   | -0.720283    | 1.92019e-06 | 6.91267e-05 | True  |
| NRMSE20 | Snake6    | Online-RLS-Root      | error    | -1.06062     |  -1.24179    | -0.879458    | 8.38268e-05 | 0.00293394  | True  |
| flip    | Alien5    | StaticPrior-Root     | red      | -0.327       |  -0.432507   | -0.221493    | 0.00100234  | 0.0340794   | True  |
| NRMSE20 | Alien5    | Online-RLS-Root      | error    | -1.44576     |  -1.91417    | -0.977345    | 0.00101836  | 0.0340794   | True  |
| flip    | Quad8     | Frozen-Causal-Root   | red      | -0.275333    |  -0.374878   | -0.175789    | 0.0015462   | 0.0494784   | True  |
| NRMSE10 | Alien5    | Online-RLS-Root      | error    | -0.79096     |  -1.10852    | -0.4734      | 0.00229424  | 0.0711213   | False |
| NRMSE20 | Quad8     | Online-RLS-Root      | error    | -0.935753    |  -1.36618    | -0.505327    | 0.00379823  | 0.113947    | False |
| NRMSE10 | Quad8     | Online-RLS-Root      | error    | -0.538085    |  -0.832713   | -0.243457    | 0.00712707  | 0.206685    | False |
| NRMSE20 | Hex12     | Online-RLS-Root      | error    | -0.688499    |  -1.0759     | -0.301097    | 0.00784832  | 0.219753    | False |
| A       | Hex12     | Random-Spline-Reflex | speed    | 10.5048      |   4.34365    | 16.666       | 0.00907825  | 0.245113    | False |
| flip    | Alien5    | Frozen-Causal-Root   | red      | -0.21975     |  -0.367103   | -0.072397    | 0.01437     | 0.37362     | False |
| A       | Quad8     | Zero-Action-Stand    | speed    | -5.25133     |  -9.34749    | -1.15517     | 0.023598    | 0.58995     | False |
| flip    | Quad8     | StaticPrior-Root     | red      | -0.306333    |  -0.552732   | -0.0599343   | 0.0260119   | 0.624286    | False |
| A       | Hex12     | Zero-Action-Stand    | speed    |  6.86351     |   0.569016   | 13.158       | 0.0388784   | 0.894203    | False |
| A       | Snake6    | Random-Spline-Reflex | speed    |  5.71618     |   0.368156   | 11.0642      | 0.0412433   | 0.907353    | False |
| A       | Quad8     | Random-Spline-Reflex | speed    |  6.76699     |   0.0503503  | 13.4836      | 0.0489482   | 1           | False |
| A       | Hex12     | Online-RLS-Root      | speed    |  6.59056     |  -0.231177   | 13.4123      | 0.0550936   | 1           | False |
| lock    | Alien5    | Frozen-Causal-Root   | red      |  0.075       |  -0.00396056 |  0.153961    | 0.0577503   | 1           | False |
| flip    | Alien5    | StaticPrior-Root     | speed    | -3.72897     |  -7.78333    |  0.325401    | 0.0630636   | 1           | False |
| lock    | Alien5    | Frozen-Causal-Root   | speed    |  2.09454     |  -0.740227   |  4.9293      | 0.10951     | 1           | False |
| A       | Snake6    | Online-RLS-Root      | speed    |  3.35041     |  -1.84776    |  8.54858     | 0.148033    | 1           | False |
| lock    | Quad8     | StaticPrior-Root     | red      | -0.000583333 |  -0.00159185 |  0.000425187 | 0.183567    | 1           | False |
| NRMSE10 | Hex12     | Online-RLS-Root      | error    | -0.160013    |  -0.478492   |  0.158467    | 0.2355      | 1           | False |
| lock    | Quad8     | Frozen-Causal-Root   | red      | -0.00175     |  -0.00606926 |  0.00256926  | 0.323561    | 1           | False |
| lock    | Quad8     | StaticPrior-Root     | speed    | -3.56736     | -12.3974     |  5.26271     | 0.324778    | 1           | False |
| lock    | Alien5    | StaticPrior-Root     | red      | -0.0311667   |  -0.126114   |  0.0637808   | 0.413655    | 1           | False |
| A       | Alien5    | Zero-Action-Stand    | speed    |  1.8508      |  -4.06746    |  7.76905     | 0.434238    | 1           | False |
| flip    | Alien5    | Frozen-Causal-Root   | speed    | -1.11231     |  -4.77643    |  2.55182     | 0.446768    | 1           | False |
| A       | Snake6    | Zero-Action-Stand    | speed    |  0.920106    |  -2.27919    |  4.1194      | 0.469306    | 1           | False |
| lock    | Quad8     | Frozen-Causal-Root   | speed    | -1.63363     |  -8.50051    |  5.23326     | 0.545024    | 1           | False |
| A       | Alien5    | Online-RLS-Root      | speed    | -1.27757     |  -6.95467    |  4.39954     | 0.565971    | 1           | False |
| lock    | Alien5    | StaticPrior-Root     | speed    |  1.2789      |  -4.79434    |  7.35214     | 0.590163    | 1           | False |
| A       | Quad8     | Online-RLS-Root      | speed    | -1.39464     |  -8.98263    |  6.19335     | 0.636713    | 1           | False |
| A       | Alien5    | Random-Spline-Reflex | speed    | -1.43957     | -10.1908     |  7.31169     | 0.671573    | 1           | False |
| flip    | Quad8     | Frozen-Causal-Root   | speed    | -1.70834     | -16.173      | 12.7563      | 0.759425    | 1           | False |
| flip    | Quad8     | StaticPrior-Root     | speed    |  0.429176    |  -5.21176    |  6.07011     | 0.843027    | 1           | False |

## 可复核范围

训练仅 Snake3、Snake4、Biped4 被动激励，单步预热后六步自回归，部署冻结。20 拍、4 结点、两轮各 48 条样条。正式训练、开环及闭环墙钟 1784 s，闭环分项合计 1710.23 s。闭环峰值分配器保留 555745280 B，上限 1.9×10⁹ B。初始压入 0，闭环 1,680 条共 1,080,000 拍均回放，五次采样最大压入 14.765900 mm。开环最大 18.476594 mm，训练最大 17.424272 mm。正式墙钟超出约 25 分钟的预估上沿。采样不能约束采样点之间的瞬时值。SE(2) 与边转置测试最大差均为 0。部署禁反传，有限性、冻结和回放检查见 results/audit.json。

![M6b](figures/m6b_root_imagined_emergence.png)
