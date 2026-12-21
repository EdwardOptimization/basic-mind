# E4.0 | 预注册 · 只测量，结束停驻

不演化、不训练、不更新锚点、不补种、不挑样。所有时间为 50 Hz 控制拍号 / 50，左闭右开。输入及逐候选 SHA-256 见文末，先锁再评。

## A
本地 gpu_physics MuJoCo 4.2.0，gcc 13.3，C++ 物理 double、神经 float32，E3 native.cpp，-O3 -march=native -fPIC -fopenmp -shared -ffp-contract=off -fno-tree-vectorize，24 线程。Warp 4.2.0、warp-lang 1.20.1，E3 原 sm_120 -O3 --fmad=false CUDA 内核、原 12 次上限。历史对比只在 Quad8 101..108 冻结底座，用原二进制和同源码重编，分别切换 contract、向量化、math-errno。健康 0–30、风暴 30–60，对照统一构建 Frozen 与两锚点每拍输出及物理，要求逐位相等，额外查全部 B。所有 B 的 R 对独立从出生无中断续跑，比较 1500 拍完整动力学积分状态、姿态缓存、队列、目标、外生游标及全脑字节，最大差和不等数要求均 0。坏通道广义力矩最大绝对值须 0。任何失败明报，不换样。

## B
Quad8 两锚点各自 101..108 历史双前、1101..1124 全新双前（唯一主组）、1101..1108 左前单膝（XML +Y 的 k1，mask 8），双前 mask 10。E3 16500 拍完整生成再取前 15000。目标 RNG(seed)，传感/力 RNG(20000+seed)，OU RNG(50000+seed)。60–270 原生命在线写入。250 与 270 秒决策前深拷贝模型、mjData、前一动作、目标和生成数、时钟及只读流索引、Brain 全字段，传感与预测始终按原规则运行。
- P 关 OU、停写、冻结 latent 及 mean。N 仅恢复正常 OU。L 在 N 上恢复写入和资格迹，TD 和速率使用冻结 mean。R 全恢复。Z 只在 P 开始清 w。
- 双前 K 同 P，仅 [275,276) 恢复正常 OU（从停留 OU 状态用当拍流）；A_anneal 从 250 起照常更新，仅输出 OU 乘 (270−t)/20，270 后 P。
- [240,270) pre 和各 [270,300) 保留实测（含翻倒）净接近速度，按旧目标距离差求和，输出连续不重叠 1/5/30 秒窗。记录平均水平速率 mm/s、绝对航向误差度、偏航速率、捕获及末捕间隔、脚部触地份额、健康执行器力限幅份额、门控后 tanh 前 OU 向量范数、开门比例、相邻开门拍 top4 集合变化率、窗端相对窗初 w 的 L2 漂移、|w|≥1.49 比例、坏通道力矩、直立（控制拍 Rzz>0）。
- 逐锚点全 24 配对，N−P、L−N、R−L、P−Z、K−P、A_anneal−P，均值、中位、均值双侧 95% t 区间、双侧配对 t 和 Wilcoxon（零差剔除，全零 p=1，未校正）。低谷按出生到 P 结束直立且 pre≥30 且 P<10，分支救回须 ≥40 mm/s 且捕获≥1。每锚点 n≥4 且 N 救回≥2/3 才确认探索依赖首要。逐锚点判，不混池。

## C
52 个小端 float32，ID 0/16 为原 DNA。E1c 后 E3 各 15，按 E3 decode 反解 z（正尺度用对数），PCG64(420032) 顺序每份取 52 个标准正态 double，σ 按 0.10/0.25/0.45 各 5，z 截至 ±4 再 decode，不重采样。8 颗 1..8，Quad8 全 10，Crawler6 按 E3 final_cfg 前八 [10,2,40,32,10,8,40,32]，质量摩擦倍率 1。四格各 256×2，长 330（纯 270–300），短 185（纯 160–180），均取 E3 长流对应前缀，防止短流因传感数组长度而改外力。保留 E3 短窗及恢复规则（Quad8 恢复，Crawler6 不恢复）。Warp 坏通道查每拍末，C++ 每子步。计 Warp solver 和 linesearch 超限打印条数。
- 每生命任一翻倒将 pure_v、pure_caps、captures 归零后，pure_mean 为均值，S=.4均值+.4中位+.2下四分位+2平均纯捕获+.25平均伤期捕获。全 32 按分数降序，同分 ID 小优先，相关用平均秩。各形态对 C++ Long 报 Spearman、Kendall b、Pearson、Top8/3。安全定义为全生命无翻倒、无健康/风暴误醒及健康动作偏差、静默无偏差、坏力矩零、有限、Quad8 回切≤200 ms。逐生命同种子报 Warp 安全但真值不安全数 / Warp 安全数及 / 全数，另报翻倒。分别判两种 Warp 时长，每种须两个形态两套分数均 ρ≥0.60 且 Top8≥5/8，才允许该时长主导。只给建议，不开下一阶段。

## 固定输入和候选
```
e9a70743cc5c606f346912c7840a987ebb3eb18fd349763ae6d4c941d0765990  ../e1c_warp_aligned/raw/quad.xml
7937f1dea91f52fbee91b34d3ef08c314ab1d839a94fbbd0f931ab77aa5a5ecb  ../e1c_warp_aligned/raw/net.bin
e9a70743cc5c606f346912c7840a987ebb3eb18fd349763ae6d4c941d0765990  ../e3_scale500k_multimorph/raw/quad.xml
7937f1dea91f52fbee91b34d3ef08c314ab1d839a94fbbd0f931ab77aa5a5ecb  ../e3_scale500k_multimorph/raw/net.bin
77f730435d93daf96cbf0ab9fa89e36c377d1c3165ebff8ecfe8ee581dc9a228  ../e3_scale500k_multimorph/raw/crawler.xml
ae2f798b93ea5fec24dcbb717bba0899348d83cd257d7d0ff72320f79277a434  ../e3_scale500k_multimorph/raw/crawler.bin
af63a664fe7979c2808523aa8af39e23cdeadb1eeab47c397fc4ce52e706fc8b  ../e1c_warp_aligned/raw/evo_dna_warp_aligned.npz
31a01827059f475917824b1c30e84a568dd5bcd12b31a6b8d39e4e26e8dc97dc  ../e3_scale500k_multimorph/raw/evo_dna_500k.npz
864d1f676eec6d845001b76d85d47d2423f9a26f33808355660a4b9ab84c7e5d  ../e1c_warp_aligned/core.hpp
9d2435c2e3287117fb34bb6fff310224bbfab6d9e992b0b5c9b8b2cf74be7ccf  ../e1c_warp_aligned/native.cpp
2e917e375666f9df95c8000995b92f006bc87b657b3935ea197cee4ca7b41e20  ../e1c_warp_aligned/build.sh
864d1f676eec6d845001b76d85d47d2423f9a26f33808355660a4b9ab84c7e5d  ../e3_scale500k_multimorph/core.hpp
8db9cb520a9fbadeab985a1bc92f26afe106ae508e2f9acb1f43698116fef7dc  ../e3_scale500k_multimorph/native.cpp
79084cb8f88aa4e8cce831fe1e3b547c6fcd0444462ab6697f312c117f174a5e  ../e3_scale500k_multimorph/build.sh
4250f74d5f6fca515eae37cbb8c82d48105c9405aa89c7ba183785f2c56f165d  ../e3_scale500k_multimorph/env.sh
e49e400f028a5a9fa62a2f56f0de2f25ac46ded9ad5014e24dc437ab21247efe  ../e3_scale500k_multimorph/sim8.py
df531470271097f899df88f31f2518f2323cf422a9079a0db75a8287ecfe70b4  ../e3_scale500k_multimorph/gpu.py
ebf869c788a4c495d464b2c3b3e8503d2d4229c231681485fcbd76cb452a8a9c  ../e3_scale500k_multimorph/policy.py
9f773e32fd9279738ded1755fbca24d97c1b79834bc8d08add6226a460ab83e2  ../e3_scale500k_multimorph/controller.cu
c3ffff0df7400d23bb7769f48ec9aff3094cdb98c9cb79d1f530afcb1b1fab2b  ../e3_scale500k_multimorph/kernels8.so
ceee8d61c5c42c2a8b13c4cbfda48a197ef1e627ab7f1f62cf673d93c580cae2  ../e3_scale500k_multimorph/kernels6.so
ad52b99ea00c03c22eab0836cd2027dd346a7393fa3f22f570f0378c580167da  ../e1c_warp_aligned/native.so
38009cb9522a462d82b8c3220e1f25d42b36b72792294c2a9350c67c126452b4  ../e3_scale500k_multimorph/native8.so
id,anchor,rep,sigma,sha256
0,E1c,0,0,b689ea7cb56668ee014fd8c94d85ccbc063f22b0782c9e900770ecbc32beafea
1,E1c,1,0.1,332c09828f5155e7c4e6dd7c28522940882ef8cd8db93fed4286bac36836209d
2,E1c,2,0.1,cdd31377ed62dfa51e3bc939e02d082e0d66300ee698c1c59687dbd156f1c471
3,E1c,3,0.1,cac4b968fc7a8c7a4db8f66dad536e17100f92211315f7b837997d9c21272a0a
4,E1c,4,0.1,2e2138b7d3a51826753d98a418926a44a19dcfdd928064fc4a836698f0032737
5,E1c,5,0.1,98a04c37b8bef4a902ca5b266a5e04b9c3d44bee5c6f11306b0dce6c26d99885
6,E1c,6,0.25,0593afde4e55026973e7d3a1ffd02e74a66cf8292a3181f00121d7bf708efd35
7,E1c,7,0.25,86b11e97f525e0338665128abec392c2f6606026f4ae2d0f761430e4aec30046
8,E1c,8,0.25,10fe78497f75a881128b2151d86ec7b52d727dec7e2dff8d47902fe82656f1ce
9,E1c,9,0.25,93550119003ecb6b6db6cd217f946479beb3ff988075079a5a5bfae352646a07
10,E1c,10,0.25,6299bd58285bd811066a4bcd10641f164ac4373188265105854384cdeb10caa9
11,E1c,11,0.45,4d82ba6acd2c5ef730d482571434cb3a73d6942151d2f4561a35f14bff87db74
12,E1c,12,0.45,ea76192409f9a21c0c7cd5ead3d5bde269ff82a2c04a1eae77deac7e0671be99
13,E1c,13,0.45,dc3cf4838933c6909eca199b0db3583837365e156e0b0e08e8e653cfc74598f3
14,E1c,14,0.45,03fc582ae3f6628e345818865156a4169541065f9df2e541cac58052bee429c4
15,E1c,15,0.45,2dde44736cdb8afc472b43a81c062870b52ffa2c3a84d6ba93003fd367dfa7e1
16,E3,0,0,853e248187f364533691a07f434e12b2e5fc2d07c457e81c58ec299c6766269d
17,E3,1,0.1,6b9b790164d71892fb979f79a073992e883e4c74086f323960a176be14f31159
18,E3,2,0.1,760bf6f1cdcd6b84a558f3e8bff3f4b1a1b803b5d9b5635b5857a01549197fcb
19,E3,3,0.1,878bf3a6ef4285db13960d1b0d7492d465c4155e6d4399ddcbe7bdd4183e47a4
20,E3,4,0.1,0f5424784ccddee1050c68c12acc903e6eca5bd617416c65b440181f3ca83ae3
21,E3,5,0.1,ff76d7bad8d0f5080dd99acb3a4edd79fea2621428a15142d096b1a891eb67f9
22,E3,6,0.25,6e9a1dd5e63f458bb19ea356959b510cd570a5bede4cc7d83ff9a3a73c627137
23,E3,7,0.25,2667a9744f05d8b2ae0c9f772bb063ae2742cf3ae1d4c273d9cc06e2dedbd474
24,E3,8,0.25,f7a7ea73010efa6308923670b91ddf34ef83769a4a4386d185c5b5fcf7c4193d
25,E3,9,0.25,e6f05ebaa768b4f8a0d7b08ad5e380a433413b8dc1b397508547ac5bc971afe1
26,E3,10,0.25,ecc0ddf74dde6b4ba8e491b980e7e9b05329e7adab04d766d684ce73a698209b
27,E3,11,0.45,cedb6e8cb68e30794dd71bbed2af4458d6ea6c7aaeaebbbf60762c8685aedc9f
28,E3,12,0.45,7df2edf5e6eb41b579d8c8604d5dd9b3a9ab92cb69e8e80736f4e2578c66e873
29,E3,13,0.45,61c143613a6abd25886e1169cd2fb9a7f8293fdfd69f03f395c87cff1d3ef743
30,E3,14,0.45,4fd1627c2b2d42fb606f2e6733a30847eb52404b709a833549031e273970e93f
31,E3,15,0.45,f4f525a55be411e60b35f2b0686b0db2be098df3a54376a9bc2a0fbe8a5d4c3d
```
