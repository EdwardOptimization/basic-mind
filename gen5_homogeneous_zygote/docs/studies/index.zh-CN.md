# 同一份小程序，用更多细胞能换来什么？

[English summary](README.md) · [数据格式与复核](data.md) · [源码映射](variants.csv) · [原始档案指纹](seals.csv) · [第 5 代实验](../../README.md)

**截至 49P，已经确认同一份手工程序能扩大记忆覆盖，并在重复使用同一规律时赚回成本。** 现有数据还不能证明，学会同一条新规律所需的全部经历会随规模下降。

## 从最新结果读起

给两个情境。第一个情境教完 24 项，第二个只教其中 1 项。若所有项目的利害一起保持或一起翻转，个体就能用这条共同规律，推断第二情境中没教过的另外 23 项。对照环境保留全部已给示范，剩下 23 项的利害分别独立抽取。

[49P 的复查](phase49p.md)固定同一份 5,571 字节的手工程序，研究者预设细胞数。每批有 128 个独立基础世界，每个世界都测两种相反的跨情境规律，先在世界内平均，再跨世界配对。

| 问题 | 独立复查中的观察 |
|---|---|
| 存下更多线索有用吗？ | 16 胞扩大到 36 胞，单题零负反馈达标率从 76.07% 提高到 100%。新增的 245 次成功全部来自低档没存全的题。 |
| 原本就能答的题更快了吗？ | 连续作答时，每条历史有 15 题两档都能调出所需线索，均首选正确。36 胞在这 15 题上平均合计少赚 358.74。该拆分属于事后检查。 |
| 成本何时收回？ | 计入建造、维护、运动、摄食和误食，36 胞首题后少 32.07 能量，23 题后多 219.85。若各题利害独立，23 题后仍少 82.76。 |
| 经历真的省了吗？ | 在连续 23 题每题均达标、可靠性至少 80% 的口径下，全程负反馈预算从 10 次降至 0 次。计入示范、前 22 题的全部实送反馈及末题首次达标前反馈，总预算从 888 升至 908 次。 |
| 自动训练也做到了吗？ | [48E](phase48e.md) 的自动训练在开发集没有一组达到联合要求。48E 手工组的独立复查因参照未过而未确认。49P 只用新世界核验冻结手工程序，保留 48E 原判。 |

![49P 复查中，36 胞相对 16 胞的能量优势从第 4 题持续为正，23 点同时区间下界从第 6 题持续为正。](payback.svg)

[开发集五项判定](../../results/homogeneous_zygote_v5/phase49p_capcost/dev/units.csv)中，容量覆盖、连续回本和单题亏损转连续获利进入[独立复查](../../results/homogeneous_zygote_v5/phase49p_capcost/fresh/units.csv)，三项均确认。另两项要求平均至少节省 8 次，开发集均差为 7.922，同时置信区间覆盖 8，均为未决。复查中随其他项目一起记录的数据不用于追加确认。

## 研究过程

每行链接到该轮的研究记录与公开数据。早期的连续选育、后期的受控示范和教师训练回答不同问题。更大的细胞上限、更多的实际细胞、记住更多项目和用更少经历学会同一个项目，需要各自的证据。


### 固定感觉和运动条件，检查内部组织的收益

| 研究记录 | 主要结果或判读范围 | 数据 |
|---|---|---|
| [11B–11D](phase11d.md) | 11B 与 11C 中止。11D 消除了部分大组织亏损，千胞档仍在八岛都低于 16 胞。 | [表格](../../results/homogeneous_zygote_v5/phase11d/) |
| [12E](phases12e-20e.md) | 有限储库与新边初始化，扩容候选 0/8 入围。 | [表格](../../results/homogeneous_zygote_v5/phase12e_explore/) |
| [13E](phases12e-20e.md) | 延长资源释放后仍有后期摄入，扩容候选 0/15 入围。 | [表格](../../results/homogeneous_zygote_v5/phase13e_explore/) |
| [14E](phases12e-20e.md) | 在同一水文中比较邻域、整流和限速，0/15 入围。 | [表格](../../results/homogeneous_zygote_v5/phase14e_explore/) |
| [15E](phases12e-20e.md) | 保护外周身份后基础盈余改善，唯一入围的参照在复查转负。 | [表格](../../results/homogeneous_zygote_v5/phase15e_explore/) |
| [16E](phases12e-20e.md) | 直接选育 64 胞的两包均真实超过 16 胞，扩容未稳定占优。 | [表格](../../results/homogeneous_zygote_v5/phase16e_explore/) |
| [17E](phases12e-20e.md) | 内到内导通率显著提高，净盈余反降。 | [表格](../../results/homogeneous_zygote_v5/phase17e_explore/) |
| [18E](phases12e-20e.md) | 首四个世界选出的亲本优势在另十二个世界明显缩小。 | [表格](../../results/homogeneous_zygote_v5/phase18e_explore/) |
| [19E](phases12e-20e.md) | W19 仍有 55.05% 的初储留在池水中，唯一入围的旧参照复查转负。 | [表格](../../results/homogeneous_zygote_v5/phase19e_explore/) |
| [20E](phases12e-20e.md) | 延长喷口节律并调整可塑性。千胞可比改权率提高，同档盈余降低。 | [表格](../../results/homogeneous_zygote_v5/phase20e_explore/) |

### 区分主动推进、经历利用和竞争收益

| 研究记录 | 主要结果或判读范围 | 数据 |
|---|---|---|
| [21P](phase21p.md) | 双史配对在开发集 5/18 入围，复查 1/5 达原线，稳健性有限。 | [表格](../../results/homogeneous_zygote_v5/phase21p_probe/) |
| [22P](phase22p.md) | 固定焦点与对手，区分混赛优势和个体扩容收益。 | [表格](../../results/homogeneous_zygote_v5/phase22p_pvp/) |
| [23E](phase23e.md) | 去掉手写趋避与搜索后重新选育，同时看单体与两类四人比赛。 | [表格](../../results/homogeneous_zygote_v5/phase23e_explore/) |
| [24P](phase24p.md) | 切断推进的对照支持主动运动价值，扩容未复现。 | [表格](../../results/homogeneous_zygote_v5/phase24p_propulsion/) |
| [25P](phase25p.md) | 两条相反经历影响测试摄取。总量与摄取构成分开计算。 | [表格](../../results/homogeneous_zygote_v5/phase25p_memory/) |
| [26E](phase26e.md) | 36 项均长大，扩容 0 项入围。 | [表格](../../results/homogeneous_zygote_v5/phase26e_explore/) |
| [27E](phase27e.md) | 组合核在 W18 出现候选，换世界后竞争项转负。 | [表格](../../results/homogeneous_zygote_v5/phase27e_explore/) |
| [28E](phase28e.md) | 吸收自抑制让同池摄入更多样，扩容 0/9 入围。 | [表格](../../results/homogeneous_zygote_v5/phase28e_explore/) |

### 在延迟、干扰和多线索下测量记忆

| 研究记录 | 主要结果或判读范围 | 数据 |
|---|---|---|
| [29P](phase29p.md) | 经过清水间隔仍有经历差异。间隔对扩容增益的影响需单列。 | [表格](../../results/homogeneous_zygote_v5/phase29p_retention/) |
| [30E](phase30e.md) | 延后供给，开发入围 4/27，复查 0/4。保留原审计行序问题。 | [表格](../../results/homogeneous_zygote_v5/phase30e_explore/) |
| [31E](phase31e.md) | 扩大选育上限后组织确实长大，开发入围项未复现。 | [表格](../../results/homogeneous_zygote_v5/phase31e_explore/) |
| [32E](phase32e.md) | 九格均新增组织，平均正盈余差均为负。 | [表格](../../results/homogeneous_zygote_v5/phase32e_explore/) |
| [33P](phase33p.md) | 复查通过的四项均为 16 胞动态交互。 | [表格](../../results/homogeneous_zygote_v5/phase33p_retention/) |
| [34E](phase34e.md) | 轮替供给提高了接触同谱且利害相反物质的机会。 | [表格](../../results/homogeneous_zygote_v5/phase34e_explore/) |
| [35P](phase35p.md) | 16 胞能利用部分单对经历，扩容 0/12 入围。 | [表格](../../results/homogeneous_zygote_v5/phase35p_multicue/) |
| [36P](phase36p.md) | 实际胞数约增至 43 倍，达标曲线未显示稳定改善。 | [表格](../../results/homogeneous_zygote_v5/phase36p_learncurve/) |
| [37P](phase37p.md) | 三种线索分开检验，旧核在末点很少达标。 | [表格](../../results/homogeneous_zygote_v5/phase37p_cueselect/) |

### 选亲、亲代经历与家系延续

| 研究记录 | 主要结果或判读范围 | 数据 |
|---|---|---|
| [38P](phase38p.md) | 选出亲本在新世界仍有小幅优势，未达到保留基线的要求。 | [表格](../../results/homogeneous_zygote_v5/phase38p_selection/) |
| [39P](phase39p.md) | 未见正确成体经历使幼体更早独立盈利。首次审计触及预算上限。 | [表格](../../results/homogeneous_zygote_v5/phase39p_parental/) |
| [40P](phase40p.md) | 连续付费繁衍中，允许焦点家系推进使孙代出现率从 8.72% 升至 19.27%。 | [表格](../../results/homogeneous_zygote_v5/phase40p_lineage/) |

### 换图、改选和失效记忆

| 研究记录 | 主要结果或判读范围 | 数据 |
|---|---|---|
| [41P](phase41p.md) | 照抄方向的全样本差超出预定范围，复查未开封。 | [表格](../../results/homogeneous_zygote_v5/phase41p_demotransfer/) |
| [42E](phase42e.md) | 共享算子的搜索偏好固定体轴，开发 0/18 入围。 | [表格](../../results/homogeneous_zygote_v5/phase42e_localop_v13/) |
| [43E](phase43e.md) | 266 字节手工程序确认可以换图改选，搜索组未过。 | [表格](../../results/homogeneous_zygote_v5/phase43e_express_search/) |
| [44E](phase44e.md) | 三种梯度训练未达到闭环迁移要求。保留原审计列序例外。 | [表格](../../results/homogeneous_zygote_v5/phase44e_grad_diag/) |
| [45P](phase45p.md) | 233/256 条错配历史退回中心，未尝到第二波段。存活与恢复分离。 | [表格](../../results/homogeneous_zygote_v5/phase45p_revsurvive_v13/) |
| [46P](phase46p.md) | 等机会牵引后与自由退出分轨测试，两轨参照均未通过。 | [表格](../../results/homogeneous_zygote_v5/phase46p_evidence_use_v12/) |
| [47P](phase47p.md) | 分别检验状态可读、原生改选与原位恢复，40 组未入围。 | [表格](../../results/homogeneous_zygote_v5/phase47p_writerevread/) |

### 可复用规律与容量成本

| 研究记录 | 主要结果或判读范围 | 数据 |
|---|---|---|
| [48E](phase48e.md) | 组合推演。自动组开发未过，手工组因独立复查参照失败未获确认。 | [表格](../../results/homogeneous_zygote_v5/phase48e_comprule/) |
| [49P](phase49p.md) | 成对翻转与连续付费。确认容量覆盖及能量回本，两项反馈节省幅度未决。 | [表格](../../results/homogeneous_zygote_v5/phase49p_capcost/) |

## 在本地核对

从仓库根目录进入本代目录。第一条检查命令只用 Python 标准库，第二条还需要 NumPy。

```bash
cd gen5_homogeneous_zygote
python3 -B scripts/verify_studies.py
python3 -IB scripts/verify_capacity.py
```

本版整理了研究记录、代表性源码与表格，以及 48E、49P 的逐题账本、程序权重和关键状态。正文中引用的全量轨迹核查、原始审计及运行记录属于研究归档，公开版可独立复核的范围见[数据说明](data.md)。[公开文件哈希](artifacts.sha256)和[原档案清单指纹](seals.csv)分别对应两套文件。
