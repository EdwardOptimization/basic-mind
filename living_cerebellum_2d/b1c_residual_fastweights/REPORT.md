# B1c ｜冻结图先验与本地残差快权重

**主候选 Prior+NLMS 总体未通过。** 下表按预注册联合门槛计通过数。Prior+RLS 是独立二阶参照，不能替代主候选。

| 模型 | 预测 | 预警 | 创伤 | 无伤首末 | 总体 |
|---|---|---|---|---|---|
| Prior+NLMS | 3/4 | 0/3 | 0/4 | 40/40 | 未通过 |
| Prior+RLS | 1/4 | 0/3 | 0/4 | 40/40 | 未通过 |

**Prior+NLMS** 在 Scale、Topo 相对 NoZ 的单步降幅分别为 +1.23%、+2.73%，十步降幅分别为 +0.99%、+4.22%。负值表示误差上升。

**Prior+RLS** 在 Scale、Topo 相对 NoZ 的单步降幅分别为 +0.79%、+3.44%，十步降幅分别为 -10.57%、-0.29%。负值表示误差上升。

NLMS 在四项外推预测中对纯 RLS 的降幅全部越过 30%。Scale 十步对 NoZ 的改善经 Holm 校正后 p=0.0849，未达到显著标准。其余三项通过。仅按 AUROC ≥0.85 且显著胜纯 RLS 计算，预警通过 3/3。三组 AUROC 都低于 NoZ，按原 B1 联合门槛计为 0/3。

Prior+NLMS 在 t=150 相对自身冻结的最大降幅为 +11.98%（JointLock），四伤均未达到 40%。

Prior+RLS 在 t=150 相对自身冻结的最大降幅为 +20.63%（PolarityFlip），四伤均未达到 40%。

**PolarityFlip** 末段 hit 节点上，Graph-NoZ 为 0.34104，Online-RLS 为 0.12715，B1b Homeo 为 0.32965，Prior+NLMS 为 0.27446，Prior+RLS 为 0.17557。

**JointLock** 末段 hit 节点上，Graph-NoZ 为 0.09862，Online-RLS 为 0.05276，B1b Homeo 为 0.09764，Prior+NLMS 为 0.07198，Prior+RLS 为 0.06609。

Prior+NLMS 在 late 对两基线的配对平均降幅都为正的创伤，全节点为 JointLock、SpringSnap、FrictionJump，hit 为 SpringSnap、FrictionJump。这些直接比较属于描述性结果。

Prior+RLS 在 late 对两基线的配对平均降幅都为正的创伤，全节点为 JointLock、SpringSnap、FrictionJump，hit 为 SpringSnap、FrictionJump。这些直接比较属于描述性结果。

两种残差层都降低了 JointLock 末段全身误差，且均低于两条基线。但只看锁死关节，两者仍落后于纯 RLS。PolarityFlip 上二阶残差比 NLMS 更接近纯 RLS，仍未追平。两伤均未在受伤节点同时超越两条基线。全身平均会掩盖局部失败。

十步预测方面，NLMS 在两个外推组都保住了相对 NoZ 的点估计优势。二阶残差在 Scale 上却放大开环误差，提示伤后局部预测与固定记忆连续预测可能存在权衡。比较的规则与校准值同时改变，现有数据无法分离二者贡献。

![B1c 同流对照](figures/b1c_residual_fastweights.png)

## 机制与校准

正式种子 31–35 共用 B1 的 16 套物理流。每套 64 身体、200 拍。实测每份 Graph-NoZ 有 12313 个 FP32 参数，净重 48.10 KiB。仅加载，前后签名一致。dev 1、2 各按 B1 正式配置训练 NoZ，链 2、3、4 各 384 条 128 拍轨迹，Adam 480 步，学习率 0.003，窗口 16。独立链 3 正常与 train 扰动流上，将两流平均单步、两流平均十步和扰动身体前 50 拍恢复 RMS 等权求和，跨种子选最小值。完整网格与记录见 train_eval.py 和 dev.jsonl。

NLMS 的 η、γ、ε 为 [0.05, 0.001, 1.0]，残差 RLS 的 λ、β 为 [0.995, 10.0]，初始 P=I/β。前者仅增加三个共享标量，每节点 W 为 18×9 共 648 字节，固定输出宽度下更新 O(d)。后者每节点另需 18×18 的 P 共 1296 字节，更新 O(d²)。计算量只描述局部更新，未计图先验和审计存档。

W 从零开始。状态、动作、常数及一跳邻居状态均值构成特征。图先验给出后态和反射概率，叠加线性残差，概率截到 [0,1]。预测完成后才用后态和二元标签形成创新。NLMS 每拍衰减旧 W，再加按特征平方和加 ε 归一的外积。RLS 用逆相关矩阵算增益。反射函数只用于环境和真值标签。十步从每十拍真值起滚动，仅输入执行动作，固定起点 W。模型不控制身体。

## 2×2 与历史标尺

按无图先验和有图先验两行理解，无更新分别为 Identity、Graph-NoZ，有二阶更新分别为 Online-RLS、Prior+RLS。Identity 保持状态、反射恒零。纯 RLS 沿用 B1 的 λ=0.97、β=1 并以未裁剪输出更新反射。残差 RLS 有独立校准且用裁剪后误差，四格比较包含这些差异。NLMS 为额外一阶臂，未单设无先验 NLMS。Homeo 只读 B1b 逐种子表。

| 组 | 模型 | 单步 | 十步 | AUROC | F1 |
|---|---|---|---|---|---|
| InDist | Identity | 0.20183 | 0.32571 | 0.50000 | 0.00000 |
| InDist | Graph-NoZ | 0.08418 | 0.11608 | 0.98430 | 0.80188 |
| InDist | Online-RLS | 0.12787 | 0.49786 | 0.69531 | 0.28652 |
| InDist | Online-Node-BP | 0.16671 | 0.78495 | 0.56909 | 0.02793 |
| InDist | B1b Homeo | 0.08051 | 0.16950 | 0.98530 | 0.80254 |
| InDist | Prior+NLMS | 0.08316 | 0.11143 | 0.97671 | 0.80394 |
| InDist | Prior+RLS | 0.08289 | 0.11495 | 0.96874 | 0.80224 |
| Scale | Identity | 0.20603 | 0.32920 | 0.50000 | 0.00000 |
| Scale | Graph-NoZ | 0.09131 | 0.12574 | 0.98282 | 0.80088 |
| Scale | Online-RLS | 0.13596 | 0.69217 | 0.68683 | 0.28566 |
| Scale | Online-Node-BP | 0.16961 | 0.73094 | 0.55562 | 0.03289 |
| Scale | B1b Homeo | 0.08749 | 0.17129 | 0.98406 | 0.80138 |
| Scale | Prior+NLMS | 0.09018 | 0.12449 | 0.97544 | 0.80270 |
| Scale | Prior+RLS | 0.09057 | 0.13899 | 0.96726 | 0.80379 |
| Topo | Identity | 0.20452 | 0.32709 | 0.50000 | 0.00000 |
| Topo | Graph-NoZ | 0.09360 | 0.14555 | 0.97586 | 0.78134 |
| Topo | Online-RLS | 0.13036 | 2.08070 | 0.68803 | 0.28052 |
| Topo | Online-Node-BP | 0.16673 | 0.72535 | 0.55605 | 0.02878 |
| Topo | B1b Homeo | 0.08856 | 0.17937 | 0.98007 | 0.79278 |
| Topo | Prior+NLMS | 0.09102 | 0.13922 | 0.96618 | 0.78408 |
| Topo | Prior+RLS | 0.09035 | 0.14564 | 0.95824 | 0.78310 |

尺度按 B1 固定八通道，子集内池化 RMS，子集等权。InDist 为链 2/3/4，Scale 为链 6/8/10，Topo 为 Y5 与四肢 7。反射 AUROC 池化节点拍，F1 阈值 0.5。下表直接比较两种残差层，正数有利于 NLMS。

| 组 | 单步降幅 | 十步降幅 | AUROC 差 |
|---|---|---|---|
| InDist | -0.32% | +3.07% | +0.00797 |
| Scale | +0.44% | +10.45% | +0.00819 |
| Topo | -0.74% | +4.45% | +0.00793 |

## 四伤和冻结反事实

每伤合并链 3、6。t=100 动作前施伤，Frozen 从此停止全部更新。pre 为 50–99，at50 为 t=150，late 为 150–199。每身体首次单拍 RMS 不高于自身伤前 RMS 的 1.5 倍记恢复，受伤拍记 0，未恢复记 100。先合两尺寸取中位，再跨种子取中位。短暂穿越也计恢复，不能据此断定末段恢复。摩擦变化影响全身，该伤 hit 仅是随机节点。

### 全节点

| 伤种 | 模型 | pre | at50 | late | 恢复拍 |
|---|---|---|---|---|---|
| JointLock | Graph-NoZ | 0.07399 | 0.10869 | 0.08744 | 0 |
| JointLock | Online-RLS | 0.10904 | 0.09688 | 0.08134 | 0 |
| JointLock | Online-Node-BP | 0.15642 | 0.13015 | 0.11042 | 0 |
| JointLock | B1b Homeo | 0.07368 | 0.10945 | 0.08675 | 0 |
| JointLock | Prior+NLMS | 0.07353 | 0.09499 | 0.07427 | 0 |
| JointLock | Prior+RLS | 0.07462 | 0.09350 | 0.07225 | 0 |
| JointLock | Frozen-NLMS | 0.07353 | 0.10792 | 0.08660 | 0 |
| JointLock | Frozen-RLS | 0.07462 | 0.11082 | 0.08957 | 0 |
| SpringSnap | Graph-NoZ | 0.07460 | 0.09259 | 0.08291 | 0 |
| SpringSnap | Online-RLS | 0.10910 | 0.13821 | 0.11064 | 0 |
| SpringSnap | Online-Node-BP | 0.15768 | 0.17481 | 0.14530 | 0 |
| SpringSnap | B1b Homeo | 0.07437 | 0.08988 | 0.08095 | 0 |
| SpringSnap | Prior+NLMS | 0.07380 | 0.08960 | 0.07943 | 0 |
| SpringSnap | Prior+RLS | 0.07467 | 0.08724 | 0.07785 | 0 |
| SpringSnap | Frozen-NLMS | 0.07380 | 0.09127 | 0.08201 | 0 |
| SpringSnap | Frozen-RLS | 0.07467 | 0.08923 | 0.08346 | 0 |
| PolarityFlip | Graph-NoZ | 0.07440 | 0.19705 | 0.19047 | 2 |
| PolarityFlip | Online-RLS | 0.10927 | 0.14789 | 0.11302 | 1 |
| PolarityFlip | Online-Node-BP | 0.15734 | 0.19054 | 0.14967 | 0 |
| PolarityFlip | B1b Homeo | 0.07426 | 0.19948 | 0.18426 | 1.5 |
| PolarityFlip | Prior+NLMS | 0.07366 | 0.18264 | 0.16034 | 2 |
| PolarityFlip | Prior+RLS | 0.07432 | 0.15598 | 0.12043 | 2 |
| PolarityFlip | Frozen-NLMS | 0.07366 | 0.19659 | 0.19005 | 2 |
| PolarityFlip | Frozen-RLS | 0.07432 | 0.19651 | 0.19121 | 2 |
| FrictionJump | Graph-NoZ | 0.07642 | 0.08475 | 0.07352 | 0 |
| FrictionJump | Online-RLS | 0.11170 | 0.13369 | 0.10433 | 0 |
| FrictionJump | Online-Node-BP | 0.16145 | 0.16423 | 0.13428 | 0 |
| FrictionJump | B1b Homeo | 0.07588 | 0.08361 | 0.07350 | 0 |
| FrictionJump | Prior+NLMS | 0.07573 | 0.08381 | 0.07230 | 0 |
| FrictionJump | Prior+RLS | 0.07640 | 0.08067 | 0.07140 | 0 |
| FrictionJump | Frozen-NLMS | 0.07573 | 0.08443 | 0.07264 | 0 |
| FrictionJump | Frozen-RLS | 0.07640 | 0.08228 | 0.07246 | 0 |

| 伤种 | 候选 | 拍段 | 对自身冻结 | 对 NoZ | 对 RLS |
|---|---|---|---|---|---|
| JointLock | Prior+NLMS | at50 | +11.98% | +12.61% | +1.95% |
| JointLock | Prior+NLMS | late | +14.21% | +15.04% | +8.69% |
| JointLock | Prior+RLS | at50 | +15.62% | +13.97% | +3.49% |
| JointLock | Prior+RLS | late | +19.31% | +17.35% | +11.18% |
| SpringSnap | Prior+NLMS | at50 | +1.82% | +3.21% | +35.17% |
| SpringSnap | Prior+NLMS | late | +3.14% | +4.18% | +28.20% |
| SpringSnap | Prior+RLS | at50 | +2.21% | +5.73% | +36.88% |
| SpringSnap | Prior+RLS | late | +6.73% | +6.09% | +29.64% |
| PolarityFlip | Prior+NLMS | at50 | +7.09% | +7.31% | -23.49% |
| PolarityFlip | Prior+NLMS | late | +15.63% | +15.82% | -41.87% |
| PolarityFlip | Prior+RLS | at50 | +20.63% | +20.84% | -5.46% |
| PolarityFlip | Prior+RLS | late | +37.01% | +36.76% | -6.56% |
| FrictionJump | Prior+NLMS | at50 | +0.72% | +1.09% | +37.31% |
| FrictionJump | Prior+NLMS | late | +0.46% | +1.64% | +30.70% |
| FrictionJump | Prior+RLS | at50 | +1.96% | +4.78% | +39.66% |
| FrictionJump | Prior+RLS | late | +1.46% | +2.86% | +31.56% |

### hit 节点

| 伤种 | 模型 | pre | at50 | late | 恢复拍 |
|---|---|---|---|---|---|
| JointLock | Graph-NoZ | 0.07393 | 0.13125 | 0.09862 | 0 |
| JointLock | Online-RLS | 0.11039 | 0.06395 | 0.05276 | 0 |
| JointLock | Online-Node-BP | 0.15827 | 0.09788 | 0.08122 | 0 |
| JointLock | B1b Homeo | 0.07398 | 0.13021 | 0.09764 | 0 |
| JointLock | Prior+NLMS | 0.07343 | 0.10723 | 0.07198 | 0 |
| JointLock | Prior+RLS | 0.07440 | 0.10301 | 0.06609 | 0 |
| JointLock | Frozen-NLMS | 0.07343 | 0.13178 | 0.09824 | 0 |
| JointLock | Frozen-RLS | 0.07440 | 0.13944 | 0.10449 | 0 |
| SpringSnap | Graph-NoZ | 0.07550 | 0.09963 | 0.09238 | 0 |
| SpringSnap | Online-RLS | 0.10921 | 0.13470 | 0.11081 | 0 |
| SpringSnap | Online-Node-BP | 0.15853 | 0.17572 | 0.14921 | 0 |
| SpringSnap | B1b Homeo | 0.07515 | 0.09217 | 0.08852 | 0 |
| SpringSnap | Prior+NLMS | 0.07460 | 0.09275 | 0.08564 | 0 |
| SpringSnap | Prior+RLS | 0.07522 | 0.08976 | 0.08229 | 0 |
| SpringSnap | Frozen-NLMS | 0.07460 | 0.09793 | 0.09133 | 0 |
| SpringSnap | Frozen-RLS | 0.07522 | 0.09594 | 0.09403 | 0 |
| PolarityFlip | Graph-NoZ | 0.07474 | 0.34443 | 0.34104 | 6 |
| PolarityFlip | Online-RLS | 0.10971 | 0.18739 | 0.12715 | 2 |
| PolarityFlip | Online-Node-BP | 0.15953 | 0.25004 | 0.17557 | 1 |
| PolarityFlip | B1b Homeo | 0.07464 | 0.35145 | 0.32965 | 6 |
| PolarityFlip | Prior+NLMS | 0.07390 | 0.31040 | 0.27446 | 6 |
| PolarityFlip | Prior+RLS | 0.07436 | 0.24539 | 0.17557 | 6 |
| PolarityFlip | Frozen-NLMS | 0.07390 | 0.34461 | 0.34113 | 6.5 |
| PolarityFlip | Frozen-RLS | 0.07436 | 0.34652 | 0.34378 | 6.5 |
| FrictionJump | Graph-NoZ | 0.07672 | 0.07931 | 0.07264 | 0 |
| FrictionJump | Online-RLS | 0.11214 | 0.13468 | 0.10340 | 0 |
| FrictionJump | Online-Node-BP | 0.16117 | 0.16546 | 0.13240 | 0 |
| FrictionJump | B1b Homeo | 0.07588 | 0.07879 | 0.07289 | 0 |
| FrictionJump | Prior+NLMS | 0.07591 | 0.07863 | 0.07144 | 0 |
| FrictionJump | Prior+RLS | 0.07643 | 0.07710 | 0.07063 | 0 |
| FrictionJump | Frozen-NLMS | 0.07591 | 0.07931 | 0.07177 | 0 |
| FrictionJump | Frozen-RLS | 0.07643 | 0.07892 | 0.07158 | 0 |

| 伤种 | 候选 | 拍段 | 对自身冻结 | 对 NoZ | 对 RLS |
|---|---|---|---|---|---|
| JointLock | Prior+NLMS | at50 | +18.64% | +18.33% | -67.67% |
| JointLock | Prior+NLMS | late | +26.70% | +26.98% | -36.43% |
| JointLock | Prior+RLS | at50 | +26.12% | +21.51% | -61.07% |
| JointLock | Prior+RLS | late | +36.70% | +32.94% | -25.26% |
| SpringSnap | Prior+NLMS | at50 | +5.26% | +6.86% | +31.15% |
| SpringSnap | Prior+NLMS | late | +6.23% | +7.28% | +22.72% |
| SpringSnap | Prior+RLS | at50 | +6.45% | +9.83% | +33.36% |
| SpringSnap | Prior+RLS | late | +12.48% | +10.90% | +25.74% |
| PolarityFlip | Prior+NLMS | at50 | +9.93% | +9.88% | -65.64% |
| PolarityFlip | Prior+NLMS | late | +19.54% | +19.52% | -115.85% |
| PolarityFlip | Prior+RLS | at50 | +29.18% | +28.75% | -30.95% |
| PolarityFlip | Prior+RLS | late | +48.93% | +48.51% | -38.08% |
| FrictionJump | Prior+NLMS | at50 | +0.86% | +0.86% | +41.62% |
| FrictionJump | Prior+NLMS | late | +0.45% | +1.63% | +30.90% |
| FrictionJump | Prior+RLS | at50 | +2.31% | +2.77% | +42.75% |
| FrictionJump | Prior+RLS | late | +1.33% | +2.74% | +31.69% |

## 稳态与漂移

首末各 16 拍。节点 W Frobenius 范数先在各子集各拍求均值与 99 分位，再等权平均。斜率取含零初值的 201 个均值对拍号回归。有限窗口不能保证长期有界。

| 组 | 模型 | 首 | 末 | 16 均值 / P99 | 100 均值 / P99 | 200 均值 / P99 | 斜率/拍 |
|---|---|---|---|---|---|---|---|
| InDist | Prior+NLMS | 0.15056 | 0.07361 | 0.03879 / 0.07932 | 0.04895 / 0.10340 | 0.06176 / 0.13186 | 0.000151293 |
| InDist | Prior+RLS | 0.15007 | 0.07197 | 0.18755 / 0.34831 | 0.22363 / 0.39751 | 0.26824 / 0.47517 | 0.000529537 |
| Scale | Prior+NLMS | 0.18889 | 0.07492 | 0.05333 / 0.13031 | 0.05338 / 0.10726 | 0.06252 / 0.12687 | 9.60937e-05 |
| Scale | Prior+RLS | 0.18413 | 0.07450 | 0.23875 / 0.49550 | 0.25305 / 0.47194 | 0.27999 / 0.47287 | 0.000372206 |
| Topo | Prior+NLMS | 0.17584 | 0.07881 | 0.04779 / 0.11433 | 0.05892 / 0.12766 | 0.07219 / 0.15702 | 0.000166099 |
| Topo | Prior+RLS | 0.17286 | 0.07681 | 0.22472 / 0.47364 | 0.26376 / 0.49347 | 0.30670 / 0.54036 | 0.000575789 |
| JointLock | Prior+NLMS | 0.16913 | 0.07176 | 0.04714 / 0.11450 | 0.05075 / 0.10403 | 0.08267 / 0.25349 | 0.000239996 |
| JointLock | Prior+RLS | 0.16615 | 0.06943 | 0.21702 / 0.42618 | 0.23850 / 0.42068 | 0.30524 / 0.66019 | 0.000600878 |
| SpringSnap | Prior+NLMS | 0.16845 | 0.07671 | 0.04647 / 0.10944 | 0.05176 / 0.11035 | 0.06989 / 0.16028 | 0.000163669 |
| SpringSnap | Prior+RLS | 0.16432 | 0.07503 | 0.21447 / 0.43476 | 0.23929 / 0.42388 | 0.28890 / 0.54021 | 0.000512589 |
| PolarityFlip | Prior+NLMS | 0.16209 | 0.15590 | 0.04271 / 0.09911 | 0.05004 / 0.09674 | 0.16520 / 0.51523 | 0.000687046 |
| PolarityFlip | Prior+RLS | 0.16012 | 0.11516 | 0.20414 / 0.40437 | 0.23190 / 0.39832 | 0.52415 / 1.23787 | 0.00194927 |
| FrictionJump | Prior+NLMS | 0.16371 | 0.07255 | 0.04344 / 0.09701 | 0.05081 / 0.10370 | 0.06095 / 0.13247 | 0.000130467 |
| FrictionJump | Prior+RLS | 0.16211 | 0.07172 | 0.20291 / 0.37698 | 0.23176 / 0.39697 | 0.26358 / 0.44345 | 0.000444308 |

## 预注册检验

每臂 22 项双侧配对 t 检验独立做 Holm 校正，显著要求方向为正且校正 p < 0.05。95% 区间未校正。误差改善取每种子 1−候选/参照，AUROC 取候选减参照。五种子只覆盖拟合变异，共用考场。Scale、Topo 各误差对 RLS 平均降幅须 ≥30% 且显著胜 NoZ。三组 AUROC 须 ≥0.85 且按 B1 显著胜 RLS 和 NoZ。每伤 at50 比自身冻结降 ≥40% 且恢复中位 ≤50。显著性仅用于指定门槛。

### Prior+NLMS

| 组 | 量 | 参照 | 改善 | 95% CI | Holm p |
|---|---|---|---|---|---|
| FrictionJump | at50 | Frozen-NLMS | +0.00725 | [+0.00519, +0.00930] | 0.0042702 |
| FrictionJump | late | Frozen-NLMS | +0.00455 | [+0.00005, +0.00905] | 0.084932 |
| InDist | auc | Graph-NoZ | -0.00759 | [-0.00901, -0.00617] | 0.0010732 |
| InDist | auc | Online-RLS | +0.28140 | [+0.27968, +0.28312] | 2.9291e-09 |
| JointLock | at50 | Frozen-NLMS | +0.11978 | [+0.10789, +0.13166] | 0.00012608 |
| JointLock | late | Frozen-NLMS | +0.14212 | [+0.12555, +0.15868] | 0.00022093 |
| PolarityFlip | at50 | Frozen-NLMS | +0.07095 | [+0.06947, +0.07243] | 3.0601e-07 |
| PolarityFlip | late | Frozen-NLMS | +0.15630 | [+0.15431, +0.15829] | 4.7837e-08 |
| Scale | auc | Graph-NoZ | -0.00738 | [-0.00863, -0.00613] | 0.00079981 |
| Scale | auc | Online-RLS | +0.28861 | [+0.28709, +0.29014] | 1.7412e-09 |
| Scale | one | Graph-NoZ | +0.01234 | [+0.00721, +0.01747] | 0.013084 |
| Scale | one | Online-RLS | +0.33672 | [+0.32335, +0.35010] | 3.7651e-06 |
| Scale | ten | Graph-NoZ | +0.00989 | [+0.00054, +0.01923] | 0.084932 |
| Scale | ten | Online-RLS | +0.82015 | [+0.81409, +0.82622] | 5.7406e-09 |
| SpringSnap | at50 | Frozen-NLMS | +0.01818 | [+0.00959, +0.02676] | 0.016741 |
| SpringSnap | late | Frozen-NLMS | +0.03144 | [+0.02658, +0.03631] | 0.00062345 |
| Topo | auc | Graph-NoZ | -0.00968 | [-0.01217, -0.00719] | 0.0033453 |
| Topo | auc | Online-RLS | +0.27814 | [+0.27249, +0.28380] | 2.9349e-07 |
| Topo | one | Graph-NoZ | +0.02733 | [+0.01674, +0.03791] | 0.012047 |
| Topo | one | Online-RLS | +0.30174 | [+0.28261, +0.32088] | 2.2775e-05 |
| Topo | ten | Graph-NoZ | +0.04216 | [+0.01585, +0.06846] | 0.033747 |
| Topo | ten | Online-RLS | +0.93309 | [+0.92732, +0.93886] | 2.9464e-09 |

### Prior+RLS

| 组 | 量 | 参照 | 改善 | 95% CI | Holm p |
|---|---|---|---|---|---|
| FrictionJump | at50 | Frozen-RLS | +0.01964 | [+0.01579, +0.02349] | 0.00072042 |
| FrictionJump | late | Frozen-RLS | +0.01460 | [+0.01279, +0.01642] | 0.00023608 |
| InDist | auc | Graph-NoZ | -0.01556 | [-0.01767, -0.01344] | 0.00030496 |
| InDist | auc | Online-RLS | +0.27343 | [+0.27106, +0.27581] | 1.1451e-08 |
| JointLock | at50 | Frozen-RLS | +0.15621 | [+0.14554, +0.16689] | 2.6302e-05 |
| JointLock | late | Frozen-RLS | +0.19308 | [+0.17529, +0.21087] | 7.9502e-05 |
| PolarityFlip | at50 | Frozen-RLS | +0.20628 | [+0.20359, +0.20896] | 4.9041e-08 |
| PolarityFlip | late | Frozen-RLS | +0.37013 | [+0.36615, +0.37410] | 2.4177e-08 |
| Scale | auc | Graph-NoZ | -0.01557 | [-0.01796, -0.01318] | 0.00038346 |
| Scale | auc | Online-RLS | +0.28043 | [+0.27768, +0.28317] | 1.7609e-08 |
| Scale | one | Graph-NoZ | +0.00795 | [-0.00286, +0.01875] | 0.22137 |
| Scale | one | Online-RLS | +0.33380 | [+0.32153, +0.34607] | 2.581e-06 |
| Scale | ten | Graph-NoZ | -0.10567 | [-0.12123, -0.09011] | 0.00037251 |
| Scale | ten | Online-RLS | +0.79919 | [+0.79403, +0.80436] | 3.6957e-09 |
| SpringSnap | at50 | Frozen-RLS | +0.02215 | [+0.01393, +0.03037] | 0.0068357 |
| SpringSnap | late | Frozen-RLS | +0.06727 | [+0.06568, +0.06886] | 5.0652e-07 |
| Topo | auc | Graph-NoZ | -0.01762 | [-0.02083, -0.01440] | 0.00065358 |
| Topo | auc | Online-RLS | +0.27021 | [+0.26364, +0.27677] | 5.2785e-07 |
| Topo | one | Graph-NoZ | +0.03443 | [+0.01787, +0.05098] | 0.013414 |
| Topo | one | Online-RLS | +0.30692 | [+0.29178, +0.32206] | 7.7557e-06 |
| Topo | ten | Graph-NoZ | -0.00295 | [-0.04934, +0.04345] | 0.86862 |
| Topo | ten | Online-RLS | +0.93000 | [+0.92491, +0.93510] | 2.0042e-09 |

## 审计与复核

使用 NVIDIA GeForce RTX 5080，PyTorch 2.11.0+cu130，FP32，关闭 TF32，确定性算法，峰值保留 418.0 MiB。物理代码、16 套轨迹、5 份权重和 240 份基线输出与 B1 同 SHA-256。400 组非 BP 部署的违规反传为 0，记录非有限值 0。80 组冻结反事实的前缀预测和 W 按位一致，冻结后 W 逐拍不变。

在本目录执行 `python3 -B verify.py` 可复算原始结果、核对报告、图与清单。B1 与 B1b 原目录须可读。仅完成 B1c，停驻。
