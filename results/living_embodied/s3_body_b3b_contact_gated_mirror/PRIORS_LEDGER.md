# B3b 先验账本

- 从 streamdna/results/04_stage25_evolved_mirror/champ_mirror_pure_seed303.bin 原样复制到 raw/phi.bin。160 B，40 个小端 float32，SHA-256 为 `d9a1a4d99d5eb851e2f5d5bbf0267af5efa01bc4a7f8c1b263443454691acf1c`。
- streamdna/bilevel/pgpe_clipup.py 原样复制为 pgpe.py，SHA-256 为 `eaf8d012362e8e148a078aa3c0a03e707494991d1e6a352730bdcc6bbb099060`。protocol.py 负责阶段切换和逐维边界。
- B3 提供四个训练 XML、碰撞筛选、GPU 与原生执行框架、门测和选择代码基础。未引入进化状态或盲测数据。原夹具缺姿态，本次用 777 号分布第一份 B 及世界 8101 原生前 500 拍重新记录三类局部输入。
- 304 B 只计遗传参数。解释器还内置 RMS、Welford 总体方差、两维递归状态、噪声、资格迹、限幅与更新规则。在线权重清零。72、73 控制脊髓负载和姿态项的更新增益，74、75 对逆模型同序生效，均为 1+tanh(raw)。A 关闭镜像，部分位点无效。手为位置伺服，断腱以一指四通道断驱实现。load 取广义约束力，不等于指尖测力。
- GPU Warp FP32 使用 cone 0，原生 C++17 FP64 使用 cone 1。夹具只检验相同输入下的动作。GPU 脊髓衰减使用显式 FMA，RMS 对正累积平方除以拍数下溢有保护。模型、源文件及门测原始记录哈希见 initial.sha256。
- B3b 只修改乘法门与前向基。前向每通道四项为 lag、两项上一拍状态乘 lag、tanh(dq) 乘 lag。接触和姿态只以 tanh(load) 与 tanh(Welford z) 进入 15 维通道私有基，观测取上一拍。局部反射和相应资格迹保留 RMS 归一化后的原始 dq、load。前向预测与归一化按通道排序求和。meter.hpp 同步按 4 项计算权重范数。
- 无形态、通道编号或损伤标记输入。执行环境知道身体、通道顺序与控制单位。控制器使用目标和感觉差的内部基线优势量、镜像惊奇、局部效能调制，外部 v 不进入更新。无固定步态、抓握、CPG、RBF、Softmax、NLMS、反传或权重搬运。A/B 共用配对随机数。独立 NumPy 另用全历史均值和总体标准差核算。
