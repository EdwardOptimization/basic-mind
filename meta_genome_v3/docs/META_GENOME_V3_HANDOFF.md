# Meta-Genome v3 · D123–D126 结项与移交

2026-12-13 · [总纲 Rev.2](NORTH_STAR_V2_DIGITAL_GENOME.md) · [交互证据页](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/EVIDENCE.html) · [终验报告](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/REPORT.md) · [机制拆账](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/MECHANISM.md) · [核验与重放](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/REPLAY.md)

**v3 通过六人同场抢食与低退避检验，未通过跨拓扑联合验收。** 相对同预算手工冠军，同场每生多 4,510.00，单机少 11,310.69。单机和同场各自的首次切换后，只有一个 v3 个体执行过预演。保留权重、身体与离线观察器作为可重放的竞争对照。当前证据不足以替换三维控制器，也未确立新的抗遗忘或预演获益规则。

## 把竞争和解题分开看

按[控制器前登记](../results/fast_track/embodied_cell_evolution/development_d123_20261213_v3/HOLDOUT.md)，训练只有两拍有向转移，第一拍推动个体到后继触面，第二拍真实分配有限食物或伤害。终验首次引入[六拍双暗栓](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/DESIGN.md)。前两对动作各拿一段食物资格并开一栓，位置依赖前序动作，末段还要求两栓都开。单机与六人同场各有 ABA、三次往返和 ABC，全新 C 与 A、B 不同。每生 R 只取寿终存活且超过初始 512 能量的盈余，死亡和没攒出正盈余者都为零。

| 角色 | 单机每生 R | 单机存活 / 24,576 | 同场每生 R | 同场存活 / 18,432 |
|---|---:|---:|---:|---:|
| v3 | 50,647.96 | 24,560 | 27,491.56 | 16,221 |
| tuned-v3 | 61,958.65 | 24,493 | 22,981.56 | 13,053 |
| v2 | 66,693.26 | 24,446 | 3,968.00 | 3,712 |
| D118 | 44,377.83 | 24,477 | 274.33 | 516 |
| blank-v3 | 8,893.74 | 9,606 | 533.67 | 753 |
| sham-v3 | 4,067.10 | 10,365 | 192.31 | 1,015 |

[17 个预定方向](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/certification/tests.csv)通过 8 个。16 个配对创始簇为独立单位，精确枚举符号，单侧 p 乘 17，并要求配对重抽的同时下界为正。三面板等权，六次座位轮换只作为簇内重复。D118 是历史参照。

- **同场**。v3 对 tuned-v3 有 15 簇占优，下界 +1,935.95，校正 p = 0.00415。对 v2、blank、sham 也全部通过。分面板对手工的差依次为 +4,943.58、+9,961.04、−1,374.62。换到从未见过的 C，优势没有维持。
- **单机**。v3 只显著超过 blank 与 sham，低于 v2 16,045.31。首界后能同时满足两栓并完成末段的比例为 28.49%，手工为 46.77%，v2 为 61.93%。单机 ABC 切到 C 的前 32 次尝试里，8,192 生中至少解通一次的分别为 2,061、4,085、5,734。见[切换窗口](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/analysis/passage.csv)。
- **退避**。单机实际 0 动作为 308 / 101,469,744，同场为 1,468 / 67,084,792，比例约 0.000304% 和 0.002188%。预演前首选与最终 0 动作逐次对应。六个面板最高 0.003668%。同场同账单 v2 的合计比例约 5.765% 和 9.261%。正式逐簇等权差为 5.7602 和 10.1426 个百分点。D122 的 20.66% 来自旧四拍考场和旧账单，不能当成同场下降幅度。

### 为什么同场赢，单机会输

[读分后的配对分解](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/decomposition/partition.csv)显示，同场双方都活到终点的 11,235 对中，v3 平均少 3,290.31。只有 v3 活下来的有 4,986 对，只有手工活下来的有 1,818 对。全部比赛结束时 v3 多活 3,168 生，第一次环境切换前这个差已达 3,163。双方同时合格领取的 12,500,750 次，二者分别拿走 5,960,555 和 5,961,427 份。胜负主要体现活到后面还能继续觅食的机会。存活分组受策略本身影响，只作描述。

[同室旧路核对](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/decomposition/routes.csv)发现，单机首次切到 B 的前 32 次，在同一房间有 A 路实收记录的入口机会中，v3 仍有 64.97% 沿用已经失效的第一动作，手工为 52.56%，v2 为 27.84%。少选 0 与能否及时改选是两个问题。此项为事后解释，没有追加检验。

## 关键限制在子槽的形成和寿命

真实的[首槽记录](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/readings/admission.csv)覆盖 51,200 次未切除出生。在每个体实际经历上，14 份基因即使放宽触感距离也无法获得建第一槽的正票。2 号只有 11 / 3,200 生开过，15 号全部在第一拍开槽。默认 0 号没有开槽。父估值与共享危险痕迹仍可局部更新，空子堆不等于没有学习。

3,211 生建过子槽，其中 139 生在切换前死亡，3,059 生到达首界时已回收清空。**只有 13 生还留有子槽，合计 4 个活跃、9 个休眠。** 首界后主组没有再建子槽，整个未切除主组没有同址平行兄弟创建。[库存复核](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/decomposition/stock.csv)与[13 条逐例](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/decomposition/instances.csv)保留了配对依据。

| 项目 | 同历史证据 | 移交判断 |
|---|---|---|
| 一步有后继预演 | 单机后段 1 生完成 9 次预演，5 次改选，R 差仅为查询费 −0.00003815 / 生，损伤与死亡不变。同场后段另一生的 436 个候选全部借用休眠槽后继 | 保留置信度、真实扣费、改选、出手分列的核查方法。没有证实预演能提高主组的留出表现 |
| 休眠与唤醒 | 单机后段 3,379 次唤醒来自 11 生，仅一个创始簇有盈余差。完整体减切除为 +1.1329，下界 0 | 未证实 v3 的分支净益。不能把同一槽反复唤醒认作多分支恢复，也不能据此推翻 v2 的特定结果 |
| 建设、保活与主动凋亡 | 子槽合成 3,217 次实扣 411,776 刻度，休眠实扣 42,734。安逸 8,187 对同活者中，分叉后主动回收 0 次，堆、结构费、盈余三项差皆零 | 计费可复用。安逸缩编未成立。分叉无法回答首次切换前回收是否过早 |
| 物理执行与观察 | 死亡不可逆、同场库存、触面后继、分叉前完整状态、无后继不得否决均核对通过 | 可复用离线观察和审计方法，具体身体费率与真实伤害映射尚未验证 |

## 交付与边界

1. [D123](../results/fast_track/embodied_cell_evolution/development_d123_20261213_v3/REPORT.md) · [实现索引](../fast_track/embodied_cell_evolution/development/mg3/README.md)。同一[身体](../results/fast_track/embodied_cell_evolution/development_d123_20261213_v3/src/CELL.md)用 284 B 有符号 int8、4 个共享隐单元和 11 个输出，持久状态 964 B，含动态堆上限 464 B。新建和重分配都收费，休眠保活费大于零，0 动作无食物。没有反传或优化器。
2. [D124](../results/fast_track/embodied_cell_evolution/development_d124_20261213_v3/REPORT.md) · [演化曲线](../results/fast_track/embodied_cell_evolution/development_d124_20261213_v3/EVOLUTION.html)。96 条谱系各 256 代，共 1,610,612,736 生、771,650,778,937 次实际接触。主组四人同场、丰枯和规律振荡，粗突变与 ±1 并用。只按 R 选育，跨代只传基因。另设正额间错配、独享、固定气候、只粗突变、重复 32 世界。5080 与 A100 先分 59 / 37，再互换，864 个科学数组一致。CPU 核完全部谱系和 7.99% 出生。
3. [D125](../results/fast_track/embodied_cell_evolution/development_d125_20261213_v3/REPORT.md) · [手工网格](../results/fast_track/embodied_cell_evolution/development_d125_20261213_v3/factorial/README.md)。按开发场校准每簇 32,768 个手工程序，另设新世界检验。该表没有永久禁建子槽的规则，冠军是登记网格内最优。两拍开发场 v3 高于手工 56.88。独享选育对照在开发竞争中只得 402.08，在单机终验却取得 75,560.94，16 簇均超过主组。该轴未进六人终验，不可据此改交。主组 16 份保持原编号，默认 0 号。
4. [D126](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/certification/verification.json)。35,840 个基础世界、700,416 次含分叉与轮换的出生，2,491,013,850 次真实出手。两卡分别与独立 C++ 逐字段比对，本机 30 线程、云主机 12 线程。跨卡核验全事件分块 SHA256、窗口及样例，差异 0。全部 8 B 逐拍收据可离线复算，完整 48 字事件仅保留样例与分块指纹。[空目录重算](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/logs/clean.log)和[补充核对](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/logs/clean_extra.log)通过。v2 与 D118 按原程序保留各自动作偏置，统一按新账单。仅在本批 D118 副本中[去掉两处禁止零收据的断言](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/validation/zero.diff)。

[观察器 ZIP](../results/fast_track/embodied_cell_evolution/development_d125_20261213_v3/meta_genome_v3_observer.zip) · [接口](../results/fast_track/embodied_cell_evolution/development_d125_20261213_v3/observer/README.md) · [封存清单](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/SHA256SUMS)。解压后在包内执行 `python -I -B mg3_shadow.py`，需要小端 Linux、Python 3.10+ 与 g++。自带 128 条开发历史，另在[112 条终验记录](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/logs/observer.log)上核对 565,456 个计费拍和 105 个活体首界快照。ZIP 的 SHA256 为 `1294ccd537685f50347656feb135071543d45a7f8f678e66c07effffdc36be89`。

本批按[开炉时总纲](../results/fast_track/embodied_cell_evolution/development_d123_20261213_v3/NORTH_STAR_SNAPSHOT.md) §5.2 实现竞争、资源和单代振荡。仍为六个离散动作，未覆盖 §5.1 的连续拮抗输出、演化快慢时间常数或睡眠合并，也未验证亲缘合作、三维迁移或通用跨领域智能。[D113–D122 旧清单](../results/fast_track/embodied_cell_evolution/development_d126_20261213_v3/logs/upstream.txt)复核通过。三维主线保持原状。D126 为停止线，保留 `bm-cell-a100` 会话。
