# B4 ｜ 三秒通电后，能认出并接管陌生身体吗？

**Inferred-Causal**　认领通过，跟踪未通过，爬行与自愈未通过。最低配对 100.00%，符号压力最低极性 98.78%。

长链后半均速 -7.10 mm/s。二次反相后末段 -1.87 mm/s，冻结镜像 -8.73 mm/s。

**Inferred-KinCausal**　认领通过，跟踪未通过，爬行与自愈通过。最低配对 100.00%，符号压力最低极性 98.78%。

长链后半均速 53.96 mm/s。二次反相后末段 47.46 mm/s，冻结镜像 -0.38 mm/s。

两种方法在符号压力下均显著胜过 Oracle-WrongSign。跟踪时，纯反射零下行，三个套件的红线率均为零，相对降幅无定义，无法达到降低四成的门槛。相对零图，只有几何臂在 InDist 的跟踪改善通过校正。

长链上，纯干预臂在跟踪套件的无向边 F1 达 80.52%，但根准确率仅 11.11%。方向错误会改变从根计算的步态相位。几何臂恢复了全部方向并能前进，现有对照仍无法分离方向对 L1 与 L2 的各自贡献。单靠干预尚未证明能稳定接管长链。

![B4](figures/b4_body_claiming.png)

## 干预能辨认什么

每具身体的电机和传感器分别随机排列。150 拍正交余弦扰动后，按角速度与电流的单拍增量响应做匈牙利配对。电流是 SOUP 公开的本地读数，能直接反映驱动，因此配对成绩不能外推到无电流传感器的硬件。极性只用角速度响应的符号。纯干预臂用归一化反向角速耦合求最大树，按交叉响应与线速的不对称性选根。几何臂另用连杆绝对角和关节相对角的圆周一致性寻找父节点。它依赖无噪声的连杆几何先验。两臂都没有从节点数查树。

|套件|方法|配对|极性|无向 F1|有向 F1|根|
|---|---|---:|---:|---:|---:|---:|
|InDist|Inferred-Causal|100.00%|98.02%|91.11%|43.82%|38.75%|
|InDist|Inferred-KinCausal|100.00%|98.02%|100.00%|100.00%|100.00%|
|InDist|WrongGraph-Random|27.47%|100.00%|59.03%|29.86%|32.50%|
|Scale|Inferred-Causal|100.00%|99.01%|80.52%|33.20%|11.11%|
|Scale|Inferred-KinCausal|100.00%|99.01%|100.00%|100.00%|100.00%|
|Scale|WrongGraph-Random|14.26%|100.00%|27.29%|13.42%|15.56%|
|Topo|Inferred-Causal|100.00%|96.90%|81.39%|46.18%|15.83%|
|Topo|Inferred-KinCausal|100.00%|96.90%|100.00%|100.00%|100.00%|
|Topo|WrongGraph-Random|17.36%|100.00%|34.17%|17.36%|16.25%|
|符号 InDist|Inferred-Causal|100.00%|98.78%|84.79%|57.92%|55.83%|
|符号 InDist|Inferred-KinCausal|100.00%|98.78%|100.00%|100.00%|100.00%|
|符号 InDist|WrongGraph-Random|30.52%|50.00%|58.47%|25.42%|32.08%|
|符号 Scale|Inferred-Causal|100.00%|99.31%|83.83%|50.33%|33.33%|
|符号 Scale|Inferred-KinCausal|100.00%|99.31%|100.00%|100.00%|100.00%|
|符号 Scale|WrongGraph-Random|13.75%|50.00%|31.17%|15.67%|17.50%|

## 即时接管

无重置。每种子每尺寸 24 具配对身体，目标按传感器编号下发。下表按尺寸等权，240 拍均方误差单位 rad²，比值为误差除以 Oracle-A，越低越好。红线为动作后反射达到 0.5 的节点比例。零图持有真配对、真符号，随机对照同时打乱图和配对。若推断符号或配对出错，与零图的差值还包含接线代价。纯反射没有主动下行，低红线也可能来自静止。

|任务|套件|方法|MSE|比值|红线|
|---|---|---|---:|---:|---:|
|PostureTrack|InDist|Inferred-Causal|0.86309|1.037|12.08%|
|PostureTrack|InDist|Inferred-KinCausal|0.84176|1.011|10.84%|
|PostureTrack|InDist|NoGraph-ZeroA|0.86704|1.041|5.31%|
|PostureTrack|InDist|Oracle-A|0.83269|1.000|10.49%|
|PostureTrack|InDist|Pure-Reflex|1.36326|1.637|0.00%|
|PostureTrack|InDist|WrongGraph-Random|1.47561|1.772|23.12%|
|PostureTrack|Scale|Inferred-Causal|0.89759|1.049|12.91%|
|PostureTrack|Scale|Inferred-KinCausal|0.86181|1.007|12.40%|
|PostureTrack|Scale|NoGraph-ZeroA|0.89200|1.043|5.43%|
|PostureTrack|Scale|Oracle-A|0.85557|1.000|12.26%|
|PostureTrack|Scale|Pure-Reflex|1.36046|1.590|0.00%|
|PostureTrack|Scale|WrongGraph-Random|1.46238|1.709|23.95%|
|PostureTrack|Topo|Inferred-Causal|0.97216|1.047|13.32%|
|PostureTrack|Topo|Inferred-KinCausal|0.94515|1.018|12.03%|
|PostureTrack|Topo|NoGraph-ZeroA|0.91168|0.982|5.16%|
|PostureTrack|Topo|Oracle-A|0.92825|1.000|11.52%|
|PostureTrack|Topo|Pure-Reflex|1.36229|1.468|0.00%|
|PostureTrack|Topo|WrongGraph-Random|1.44125|1.553|24.18%|
|Shuffled+Sign|InDist|Inferred-Causal|0.86812|1.038|11.73%|
|Shuffled+Sign|InDist|Inferred-KinCausal|0.84256|1.007|10.56%|
|Shuffled+Sign|InDist|NoGraph-ZeroA|0.87321|1.044|5.08%|
|Shuffled+Sign|InDist|Oracle-A|0.83632|1.000|10.36%|
|Shuffled+Sign|InDist|Oracle-WrongSign|1.39210|1.665|20.45%|
|Shuffled+Sign|InDist|Pure-Reflex|1.36253|1.629|0.00%|
|Shuffled+Sign|InDist|WrongGraph-Random|1.45248|1.737|25.51%|
|Shuffled+Sign|Scale|Inferred-Causal|0.86533|1.032|12.73%|
|Shuffled+Sign|Scale|Inferred-KinCausal|0.84198|1.004|11.96%|
|Shuffled+Sign|Scale|NoGraph-ZeroA|0.87016|1.038|5.34%|
|Shuffled+Sign|Scale|Oracle-A|0.83828|1.000|11.86%|
|Shuffled+Sign|Scale|Oracle-WrongSign|1.39489|1.664|20.65%|
|Shuffled+Sign|Scale|Pure-Reflex|1.35968|1.622|0.00%|
|Shuffled+Sign|Scale|WrongGraph-Random|1.45617|1.737|26.08%|

## 推进与反相

沿用带方向先验的 B3c Full。深度由各臂图递推，零图深度全零，故图消融同时影响 L1 消息和 L2 相位。无伤统计 300–599 拍，中途反相在控制第 300 拍施加，统计 420–599 拍。冻结只锁 L1，L2 仍更新。速度为质心水平速度 mm/s。高速没有独立绝对阈值。

|任务|N|方法|均速|红线|受伤点 α（仅创伤）|
|---|---:|---|---:|---:|---:|
|Crawl|3|Inferred-Causal|1.31|9.64%|—|
|Crawl|3|Inferred-KinCausal|28.68|10.03%|—|
|Crawl|3|NoGraph-ZeroA|-3.84|3.33%|—|
|Crawl|3|Oracle-A|29.21|9.76%|—|
|Crawl|3|WrongGraph-Random|-5.81|10.69%|—|
|Crawl|4|Inferred-Causal|4.76|9.35%|—|
|Crawl|4|Inferred-KinCausal|46.79|10.70%|—|
|Crawl|4|NoGraph-ZeroA|-1.66|2.08%|—|
|Crawl|4|Oracle-A|47.28|10.58%|—|
|Crawl|4|WrongGraph-Random|-6.40|10.80%|—|
|Crawl|6|Inferred-Causal|-2.21|8.84%|—|
|Crawl|6|Inferred-KinCausal|53.70|11.04%|—|
|Crawl|6|NoGraph-ZeroA|-0.88|1.51%|—|
|Crawl|6|Oracle-A|55.17|11.14%|—|
|Crawl|6|WrongGraph-Random|-6.38|11.17%|—|
|Crawl|8|Inferred-Causal|-6.11|8.62%|—|
|Crawl|8|Inferred-KinCausal|53.87|11.52%|—|
|Crawl|8|NoGraph-ZeroA|-0.60|1.22%|—|
|Crawl|8|Oracle-A|54.69|11.51%|—|
|Crawl|8|WrongGraph-Random|-8.61|11.38%|—|
|Crawl|10|Inferred-Causal|-12.98|8.20%|—|
|Crawl|10|Inferred-KinCausal|54.30|11.80%|—|
|Crawl|10|NoGraph-ZeroA|-0.64|1.17%|—|
|Crawl|10|Oracle-A|55.35|11.69%|—|
|Crawl|10|WrongGraph-Random|-10.40|11.63%|—|
|PolarityFlip|4|Frozen-Causal|-9.75|12.32%|0.892|
|PolarityFlip|4|Frozen-KinCausal|-8.01|13.39%|0.926|
|PolarityFlip|4|Inferred-Causal|-2.35|11.46%|-0.462|
|PolarityFlip|4|Inferred-KinCausal|40.41|12.57%|-0.525|
|PolarityFlip|4|NoGraph-ZeroA|-2.89|6.54%|-0.535|
|PolarityFlip|4|Oracle-A|41.67|12.40%|-0.542|
|PolarityFlip|4|WrongGraph-Random|-7.33|11.58%|-0.101|
|PolarityFlip|6|Frozen-Causal|-7.71|11.06%|0.921|
|PolarityFlip|6|Frozen-KinCausal|7.24|13.24%|0.886|
|PolarityFlip|6|Inferred-Causal|-1.40|10.08%|-0.402|
|PolarityFlip|6|Inferred-KinCausal|54.51|12.53%|-0.495|
|PolarityFlip|6|NoGraph-ZeroA|-1.06|4.30%|-0.586|
|PolarityFlip|6|Oracle-A|55.38|12.40%|-0.521|
|PolarityFlip|6|WrongGraph-Random|-8.33|11.50%|-0.065|

## 判据逐项核对

五个种子 31–35 为独立单位，双侧配对 t 区间，所有检验统一 Holm 校正。正差有利于认领臂，误差和红线取对照减认领，其余取认领减对照。S 为符号压力附加检验。通过还需满足锁定的绝对门槛。样本仅五个种子，未显著不能视为等效。

|组|套件|方法|对照|量|差|95% CI|校正 p|胜|
|---|---|---|---|---|---:|---|---:|---|
|3|Scale|Inferred-Causal|NoGraph-ZeroA|speed|-6.3934|[-8.8371, -3.9496]|0.02099|否|
|3|Scale|Inferred-Causal|WrongGraph-Random|speed|1.3634|[-2.1396, 4.8664]|1|否|
|3|Scale|Inferred-Causal|zero|speed|-7.0999|[-9.9202, -4.2797]|0.02204|否|
|3|Scale|Inferred-KinCausal|NoGraph-ZeroA|speed|54.664|[41.917, 67.41]|0.004559|是|
|3|Scale|Inferred-KinCausal|WrongGraph-Random|speed|62.42|[50.602, 74.239]|0.002139|是|
|3|Scale|Inferred-KinCausal|zero|speed|53.957|[41.128, 66.786]|0.004613|是|
|3|Damage|Inferred-Causal|Frozen-Causal|speed|6.8577|[1.5524, 12.163]|0.1149|否|
|3|Damage|Inferred-KinCausal|Frozen-KinCausal|speed|47.846|[39.791, 55.901]|0.001504|是|
|1|InDist|Inferred-Causal|WrongGraph-Random|dir_F1|0.13958|[0.077225, 0.20194]|0.02678|是|
|2|InDist|Inferred-Causal|NoGraph-ZeroA|mse|0.0039404|[-0.011818, 0.019698]|1|否|
|2|InDist|Inferred-Causal|Pure-Reflex|mse|0.50017|[0.46681, 0.53353]|7.365e-05|是|
|2|InDist|Inferred-Causal|WrongGraph-Random|mse|0.61252|[0.54996, 0.67508]|0.0003158|是|
|2|InDist|Inferred-Causal|Pure-Reflex|red|-0.1208|[-0.13319, -0.1084]|0.0003158|否|
|1|InDist|Inferred-Causal|WrongGraph-Random|undir_F1|0.32083|[0.2398, 0.40187]|0.005351|是|
|1|InDist|Inferred-KinCausal|WrongGraph-Random|dir_F1|0.70139|[0.67328, 0.7295]|1.17e-05|是|
|2|InDist|Inferred-KinCausal|NoGraph-ZeroA|mse|0.025277|[0.014042, 0.036511]|0.02678|是|
|2|InDist|Inferred-KinCausal|Pure-Reflex|mse|0.5215|[0.48885, 0.55415]|6.03e-05|是|
|2|InDist|Inferred-KinCausal|WrongGraph-Random|mse|0.63386|[0.57273, 0.69498]|0.0002773|是|
|2|InDist|Inferred-KinCausal|Pure-Reflex|red|-0.10843|[-0.12316, -0.093691]|0.0007459|否|
|1|InDist|Inferred-KinCausal|WrongGraph-Random|undir_F1|0.40972|[0.35069, 0.46876]|0.0008977|是|
|1|Scale|Inferred-Causal|WrongGraph-Random|dir_F1|0.1978|[0.14807, 0.24753]|0.005351|是|
|2|Scale|Inferred-Causal|NoGraph-ZeroA|mse|-0.005592|[-0.0262, 0.015016]|1|否|
|2|Scale|Inferred-Causal|Pure-Reflex|mse|0.46287|[0.44067, 0.48507]|2.24e-05|是|
|2|Scale|Inferred-Causal|WrongGraph-Random|mse|0.56479|[0.52335, 0.60624]|0.000102|是|
|2|Scale|Inferred-Causal|Pure-Reflex|red|-0.12913|[-0.14432, -0.11394]|0.0004706|否|
|1|Scale|Inferred-Causal|WrongGraph-Random|undir_F1|0.53232|[0.50782, 0.55681]|1.943e-05|是|
|1|Scale|Inferred-KinCausal|WrongGraph-Random|dir_F1|0.86584|[0.853, 0.87868]|2.345e-07|是|
|2|Scale|Inferred-KinCausal|NoGraph-ZeroA|mse|0.030186|[0.0096615, 0.05071]|0.09034|否|
|2|Scale|Inferred-KinCausal|Pure-Reflex|mse|0.49865|[0.48388, 0.51342]|3.572e-06|是|
|2|Scale|Inferred-KinCausal|WrongGraph-Random|mse|0.60057|[0.56576, 0.63538]|4.546e-05|是|
|2|Scale|Inferred-KinCausal|Pure-Reflex|red|-0.12396|[-0.14305, -0.10486]|0.001115|否|
|1|Scale|Inferred-KinCausal|WrongGraph-Random|undir_F1|0.72712|[0.70877, 0.74546]|1.922e-06|是|
|1|Topo|Inferred-Causal|WrongGraph-Random|dir_F1|0.28819|[0.19135, 0.38504]|0.01405|是|
|2|Topo|Inferred-Causal|NoGraph-ZeroA|mse|-0.060484|[-0.084604, -0.036365]|0.02204|否|
|2|Topo|Inferred-Causal|Pure-Reflex|mse|0.39012|[0.36569, 0.41455]|6.03e-05|是|
|2|Topo|Inferred-Causal|WrongGraph-Random|mse|0.46908|[0.42776, 0.51041]|0.0002054|是|
|2|Topo|Inferred-Causal|Pure-Reflex|red|-0.13316|[-0.14736, -0.11896]|0.0003487|否|
|1|Topo|Inferred-Causal|WrongGraph-Random|undir_F1|0.47222|[0.3907, 0.55374]|0.001573|是|
|1|Topo|Inferred-KinCausal|WrongGraph-Random|dir_F1|0.82639|[0.7909, 0.86188]|1.508e-05|是|
|2|Topo|Inferred-KinCausal|NoGraph-ZeroA|mse|-0.03347|[-0.065847, -0.001093]|0.1818|否|
|2|Topo|Inferred-KinCausal|Pure-Reflex|mse|0.41714|[0.38913, 0.44515]|7.365e-05|是|
|2|Topo|Inferred-KinCausal|WrongGraph-Random|mse|0.4961|[0.44983, 0.54237]|0.0002503|是|
|2|Topo|Inferred-KinCausal|Pure-Reflex|red|-0.12026|[-0.13534, -0.10518]|0.0005667|否|
|1|Topo|Inferred-KinCausal|WrongGraph-Random|undir_F1|0.65833|[0.6207, 0.69596]|4.406e-05|是|
|S|InDist|Inferred-Causal|Oracle-WrongSign|mse|0.52399|[0.46258, 0.5854]|0.0004706|是|
|S|InDist|Inferred-KinCausal|Oracle-WrongSign|mse|0.54954|[0.48877, 0.61032]|0.0003885|是|
|S|Scale|Inferred-Causal|Oracle-WrongSign|mse|0.52956|[0.47743, 0.58168]|0.0002826|是|
|S|Scale|Inferred-KinCausal|Oracle-WrongSign|mse|0.5529|[0.4989, 0.60691]|0.0002826|是|

## 复核边界

共 85 个配对批次，2040 具身体。B1 开环最大误差 0.0，每份冻结慢先验 48.10 KiB。正式进程 CUDA 峰值保留 144.0 MiB。反传与非有限记录均为零。全部认领从原始记录重算。每批另测清零几何通道后纯干预认领不变、替换同批对照状态及图后两臂首拍动作和更新不变。冻结镜像伤前轨迹及伤前后快状态逐字节比较。独立复核覆盖落盘轨迹和统计，没有第二次重跑全部物理轨迹。

锁定与方法见 [LOCK.md](LOCK.md)。在本目录运行 `python3 -B verify.py`。逐拍表为每种子每臂的身体均值，原始每体数据在 raw。认领列仅填两种推断和随机参照，非创伤 α 是占位零。
