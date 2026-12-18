# 12E–20E · 九轮快速探索

40 包、2,293,760 次选育出生。每包的单体开发表有 4 岛 × 256 世界 × 4 容量 × 完整与静默两臂，合计 327,680 条生命。四人选育，单体扩容。只在本轮定义的对照之间读差值。逐包台账 · 开发账

## 按问题找对应轮次

| 轮次 | 改了什么 | 开发入围 | 下次不必再猜的事 |
|---|---|---:|---|
| [12E](../../results/homogeneous_zygote_v5/phase12e_explore) | W12 有限储库，拆开源位置和正负号。新边、整流、慢膜串联 | 0/8 | 候选的 16 档已从参照约 10.25 万降到约 5 万。整套萌发变化有风险，不能只怪某条感觉边 |
| [13E](../../results/homogeneous_zygote_v5/phase13e_explore) | W13 限流，四个候选独立从参照分叉 | 0/15 | 后半程仍有约 31.79% 释放和 51.64% 正摄入。Cand-A 千胞高于参照 4,537，低于自身 16 档 23,178 |
| [14E](../../results/homogeneous_zygote_v5/phase14e_explore) | 固定 W13，邻域接线、泄漏整流、低能限速和联合包 | 0/15 | 联合包连 16 档也降至约 6.86 万。索引邻近会受尾胞填洞影响，未建立物理分层 |
| [15E](../../results/homogeneous_zygote_v5/phase15e_explore) | W13/W15 × K0/K1/K2，引入外周保护与发育变化 | 1/18 | K1 可提高绝对 R，静默时跨档摄入接近。入围的是 K0 的 Ref-W13@64，换世界反向 |
| [16E](../../results/homogeneous_zygote_v5/phase16e_explore) | W15 上两核分别在 16、64 选育 | 1/6 | 64 档直接选育有约 59% 活拍实际超过 16，仍未稳定找到优势。两诊断包不参筛。Ref-0@64 复查反向 |
| [17E](../../results/homogeneous_zygote_v5/phase17e_explore) | W15/W17 × K1/K3，改清水推进与内部接收增益 | 0/12 | W15 千胞内到内边际导通率约 8% → 98%，R 仍从 114,341 降至 88,373。导通不保证有用 |
| [18E](../../results/homogeneous_zygote_v5/phase18e_explore) | W15/W18 × 每代 4 或 16 个世界 | 0/12 | 16 世界是四倍出生量。W18 同对双成员摄入约 84%，仅说明有接触机会 |
| [19E](../../results/homogeneous_zygote_v5/phase19e_explore) | W18/W19 × K1/K4，平均池化和时间常数 | 1/12 | Ref-W18@64 复查反向。W19 绝对摄入低，不能简单归为全部排海 |
| [20E](../../results/homogeneous_zygote_v5/phase20e_explore) | W18/W20 × K4/K5，慢脉冲、资格迹与初值 | 0/12 | W18 千胞可比权重变化率 0.1941% → 7.4082%，同档净盈余少 4,422。活动率不能当作学习速度 |

三次锁定复查和留一复算 · 16E 选育暴露 · [17E 边际导通](../../results/homogeneous_zygote_v5/phase17e_explore/development/conduction.csv) · [20E 改权采样](../../results/homogeneous_zygote_v5/phase20e_explore/development/plasticity.csv)

## 18E · 选择信号有多大

同群体用前四个世界选，余十二个世界旁听。W15 的入选者样本内领先约 39,246，余下世界约 736。W18 为约 42,415 与 490。重叠折和代间继承使这些行相互依赖。它们提示要检查排名能否迁移，不能由此断定某一世界数最优。选择旁听 · [同世界 NW 差](../../results/homogeneous_zygote_v5/phase18e_explore/development/nw_contrasts.csv)

## 19E · 那些没吃到的物质去了哪里

下表为本 Wiki 复算。每行合并对应的两个包、四档容量，**只看完整臂、全体 8,192 生**。六种物质均计，按总量相除，初始池量为零。取两位小数后可能相差 0.01 点。

| 19E 世界 | 末池中 | 余储 | 喷口回流 | 排口流出 | 全部吸收 |
|---|---:|---:|---:|---:|---:|
| W18 | 17.03% | 4.83% | 19.75% | 56.00% | 2.39% |
| W19 | 55.05% | 2.11% | 0 | 40.25% | 2.59% |

W19 平均初储 68.94 万，W18 约 833 万。**吸收比例相近，绝对量相差很大。** W19 前 96 拍释放 301,670，占全期释放 44.70%，约占初储 43.76%。同窗 `intake_mean` 是正焓摄入，不能拿它和全物种吸收混除。末态账不能恢复分子路径，也不能单独识别没有推进头的因果效应。[释放表](../../results/homogeneous_zygote_v5/phase19e_explore/development/release96.csv) · 各包守恒去向

[研究索引](README.md) · [原始清单指纹](seals.csv)
