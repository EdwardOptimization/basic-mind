# L1h 正式预注册与封存

本地 RTX 5080 与 Ryzen 9 9950X3D，MuJoCo 4.0.0。封存前已完成训练、只读验证和开发检查。正式入口只接受本文件与清单哈希匹配且预门重新通过的状态。第一次启动记录 raw/started.json，禁止重选、重跑或删除样本。仅允许对同一批原始输出做独立回放、复核与展示。所有数值常量以清单中的源码为准。

## 已锁定的选择

- 训练 1–12。两种 OU 各 6 份同先验 × 12，按 0.75 pure + 0.25 late 选中 40 维 OU。26 个 float32，先验独立 N(0,0.64²)。主臂 warm.pt 只用 actor、pred 和 scale。对 38 路标准化预测偏差统一积累连续证据，实测幅度抑制，平滑正反馈控制表达。CCIPCA 在线中心化、逐方向消去与正交化，三维加常量和本动作。首次唤醒永久冻结投影。资格迹和进展偏差相乘，限幅前增益关于二者分别为偶函数。健康 W 从零开始。
- GPU 精英分布 28 代，每代 20 份 × 5 条。120 s 损伤含 20 s 探针，5 s 恢复。训练单膝 1/3/5/7、对角 1+7/3+5、双前 1+3。终选 11 候选各 12 × 5 条新流，150 s 损伤含 30 s 探针，按 0.65 pure + 0.25 late + 0.10 injury − 85 fall 的均值减半个跨种子标准误（总体标准差口径）选 center6。13–16 单独评估每代中心和最终候选，每种子 4 流，与初代全体 20 份同流比较。验证无反馈。双后 5+7 在正式前绝不联合使用。
- 开发 101–104 全留。健康均速至少 450，直立 100%，零运动更新、零动作差、零风暴误醒，未翻倒回切不超过 200 ms，p99 小于 0.2 ms，奇性及零漂移误差小于 1e-6，DNA 小于 1024 B。验证净增、开发末速、纯速、相对冻结探索、相对配对先验、爬升分别至少 25、80、70、35、30、25 mm/s。逐项结果见 results/precheck.json。

## 正式样本与测量

种子 301–316 全量配对，前膝 1+3 每种子 CrutchFree-StreamDNA、Explore-Frozen、RandomDNA、Frozen-Base、L1e-HandRef，后膝 5+7 仅主臂、Explore-Frozen、Frozen-Base。合计 80+48。每条 16500 拍，每拍 4 × 5 ms，延迟一拍施加 0.68 倍前动作。按 Quad.reset() 默认体型，环境随机流 s，天气 20000+s，OU 50000+s，RandomDNA 各自独立用 NumPy default_rng(730000+s) 抽同一先验。冻结探索仍更新进展均线和 OU，禁止 W 写入。Frozen-Base 只输出基础动作。手写组独立 Python 进程，沿用白名单 Gate、基底、Stream 默认参数和激活拍 tick 时钟。探针统一停止更新与主动探索，环境噪声仍在。

[0,30) 健康，[30,60) 观测及外力标准差同时十倍，[60,300) 指定两膝 gear=0、阻尼 10，无途中过渡或重置，[300,330) 恢复。距离缩短量除时间为目标进展速度，mm/s，负值保留。early 为 [90,120)，late_v 为 [240,300)，late_cap 为同一窗口目标捕获数，pure_v 为 [270,300)。直立 Rzz>0.7，任一拍 Rzz<0 为翻倒。回切采用恢复期最后非零表达拍结束时刻，静默期不允许任何动作差异。解释度为更新前投影的累计捕获能量与在线中心化能量之比。p99 包括基础前向、调制、预测与学习，剔除物理步和日志。

## 十项主检验和独立核验

下列全部为主臂减比较对象，按种子配对，n=16，翻倒全留。两侧配对 t 和绝对非零差平均秩的精确双侧符号枚举 Wilcoxon，零差去秩，等秩平均，统计量绝对值大于等于观测者计入尾部。两个 p 值家族分别跨十项做 Holm，二者都严格小于 0.05 且均差正才通过。各组全过才支持该组主张。95% t 区间未做多重校正，只作描述。未显著不判等效。

|组|位置|比较对象|指标|
|---|---|---|---|
|C1|前|Explore-Frozen|late_v、late_cap|
|C1|前|Frozen-Base|pure_v|
|C1|前|自身 early|late_v|
|C2|前|RandomDNA|late_v、pure_v|
|C3|前|L1e-HandRef|late_v、pure_v|
|C4|后|Explore-Frozen|late_v、pure_v|

C0 单独核验源码、运行时项目文件白名单、SHA、奇对称与零漂移、探针停更、重算动作和独立物理回放。对 128 条全部损伤子步检查两通道零传动力矩，在影子环境干预失效通道控制量并篡改力矩读数，检查观测、轨迹、捕获和进展。C5 前后各自按开发预门 1 的主臂条件报告，不删翻倒，只有回切按未翻倒者。verify 返回 0 代表数据及复算完整，科学判据单列。

## SHA-256 清单

~~~
0a32d6c6f966186e627050ae0fb6c714d1788b0001bb62cce6e772a8878a648a  analysis.py
687ebedb5324d42c6c2bbd668199f5d8b3ac6d1e4d8c1973dc5a0b30dc644110  audit_core.py
f1d6d0b5732589f7bae88e8ac63763cca54e28afd8801d2d97518ef5be796ffe  breed.py
516dd395f4dc8466b0ee8a170928c766f81fbf3afe1c1476044a62720090b97a  choose.py
18ce0b9634aa536dca34335866b8830251ab8adfaf312fe2800535d30a17f475  engine.py
d514881efcf4e954cd160538fc9be6d9c6fac5bc104a1a2ff6b593859715bcc9  equivalence.py
db5b97e34396113d777841f930a721a40bc0c962e6f27b0e2474d13b0435a735  evaluate.py
1008589d0332494722cafcb8d93c98a394615a12e2eb42c3dec6b512ea42cc84  formal.py
f0a6252f0563eed61f4b4ddc1d891d2a485f87cd752b9ceb50763f7964124ba0  guard.py
f90335e2d6e8dcf4beeb0da8407b52adacbf58ca84dc88dd1346cbd5c9d74459  hand.py
72e1ae224bc5d4609aea0d351610156280bc29a7e2b0516313233ed4e14a6776  pilot.py
41d51e297cb603f51e7a4c4378e47b4861df9251ca9adb134ca2b46d49496c46  preflight.py
076aaf5af9eda09da03a99491123dc0bcffbc0f994aa6236b9a7d52a5d2e72f1  reference.py
78b601c776f222325474c14709b61f00818da005194510dfc53f48304ce773cc  replay.py
dfdb52ecae54043679e91f0b693d2d931c8ee44dda9fd1edd25f58dd11898039  replay_formal.py
a087297949a67aedfff6e110a664ac55cd3acbeea792a35a44b1ee806c8accb9  seal.py
86094982a4a24432d712b478a79a3be030066afbf595ac82014e04a2f35259c5  statistics_plan.py
24660d7702d22ec0df06ef420e9a757d48f7707a4316ff2b028f9d49df7fc02d  verify.py
5bf703874187bd81138b7841b6ff0e3a310112404a2ac789f3499323a0b0f93f  brain.cpp
93cc7f523fbdd2177d5b1cf2e44e02a77524e96666b8f473ef9116b551dca643  probe.cpp
edea99dfee8da301e5c6f8a3f34b113c2b78769987630f938e7df9ab527f1cb1  brain.so
eafc822f184623094cfb085203d5a24ee4df36586205216be0657c501a59f4f4  probe.so
ff76d610957a2bd73402940ede9fb577044bc9f5cbed567c76d35dc7579a9b4d  build.sh
58e96361ae00af5843b8ff9bdeb7737dda6d9c1ab15bf596f6edb8256b1aca7c  build_probe.sh
9a97300871e18931666dcb56e2f39475a27681136bdb676494501ad088d4207e  raw/generations.npz
17833ce044efc1794f5ab76b4b60cc05b19964cbf0370faa24f82d3cae198275  raw/stream_dna.npz
ec021c2cfc79d62bfaccc9377faa5930cdf38b1830daa85954d87d196bddec67  raw/dev.npy
435b75fb4de72d35668915afb19a3de46b16a73c72237ec6b107d46d06ba36fb  raw/paired_prior.npy
a71a17cf526ae81f3f32fcb03979c4d40b09a07600e43d5c7c3aaeaeacc07752  raw/pilot_genes.npy
0342385fcb1f3f2cefbb34d174bd3dcc2343683c79b40b765719cb302f0b34ea  raw/reference.npy
f03f54b5ff60ef06794479d87ca8e04ecde95059afc4105e36fd266ca1c9b58d  raw/mode.json
69bfbf9e23b0559b6289e08e251ed8735e53c2cebb651ab65d432327bd6a882a  raw/selection.json
dae326eb878a1b4b24512aaaba5860a80841c88f9a0d95c96fc55d2aaaa728e7  results/dev_summary.csv
c661e58f79db592f1da814f28d63559a0ccce7f771dbbd4978e24610c2081e7a  results/evolution.csv
3d157299944defefc1426faca1870d286be0b44090f3f246c8fd7e844bb9641f  results/modes.csv
957b6931aba879fac171cef21cc931d21995d0f0768ff8d47e84c3f47ad7780c  results/retest.csv
dae326eb878a1b4b24512aaaba5860a80841c88f9a0d95c96fc55d2aaaa728e7  results/summary.csv
c9bf7b63729392103128c99b9eca6d3873a8d813433aadbb10e4eeb650b6840f  results/training.csv
2651fb675b595de1ab96e55ce4fb3239f9e4a8d4db7cd5f9d562d13739f57375  results/validation.csv
efb5eaafde5aade52607c7ba56e316b4548bb037cefe1bebd58c8e2c46a691e5  results/access.json
179422d491bbef6222c65de4f906f433b0fae0b97b26e7195b7f2f6493056a32  results/precheck.json
0598dae40d314dfeff4c54557f9ea835378fbca8f79d1c733dd62d74737945bf  results/reference.json
f273c70ef0737d587f8b4bd7a7d7fe4a37922e18b0009808f41706c84e1b2094  results/replay.json
~~~
