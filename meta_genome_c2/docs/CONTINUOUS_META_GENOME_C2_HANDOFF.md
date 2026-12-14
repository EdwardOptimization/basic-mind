# Continuous Meta-Genome c2 · D159–D162 交接

**延迟信用已经接通。演化主组赢得六人抢食，未赢单机，也没有学会可靠的跨长廊组合记忆。** 预登记 48 项通过 7 项。c1 与本批 c2 均保留在本机，公开仓仍为 `771fe77`。未改三维主线。

## 双战场结论

|主组与 tuned 正面比较|单机|六人同场|
|---|---:|---:|
|每个出生的主组 R|8,972.85|3,220.11|
|同题或相遇的 tuned R|10,048.86|568.12|
|主组减 tuned|−1,076.01|+2,651.98|
|主组胜出簇数|2/16|16/16|
|同时下界|−1,861.66|+1,381.07|
|单侧校正 p|1.000000|0.000732|
|完整主组 opposite_b|50.034%|49.951%|

每份程序只按所有出生的 `max(E末 − E初, 0)` 之和选育，死亡计零。六人场主组对不同对手只比较实际相遇的同场席次。表中对手账与使用全部主组生命的记忆指标分母不同。按 16 个创始簇配对，三日程等权。完整结果见 [D162 报告](../results/fast_track/embodied_cell_evolution/development_d162_20261214_c2/REPORT.md)、[48 项门禁](../results/fast_track/embodied_cell_evolution/development_d162_20261214_c2/score/gates.csv)和[原始簇差及检验](../results/fast_track/embodied_cell_evolution/development_d162_20261214_c2/score/tests.json)。

- 两场都胜过 blank 和 sham。六人另胜 tuned。相对独立选育的单胞、禁突触、禁分化、单树突，均未取得校正后优势。
- 同史切除中，两场唯一同时成立的结果是关闭受阻制动与稳态松弛后，每生盈余分别少 3,292.28、1,405.77 卡。两项同时切除，无法分摊单项贡献。减伤 0/2、组合记忆 0/4、结构 0/6。
- 首次换律时，相遇的主组仍有 2,933/4,320 存活，tuned 为 676/4,320。六人场主组每生多取 4,196.25 卡末盘。单机把双方都到达的相同趟次取交集，再固定近提示配对相反远提示，主组为 66,812/133,562，tuned 为 99,209/133,562。同生命同段、前后都到达的样本中，tuned 从段首 48.42% 到段尾 94.71%，主组从 49.41% 到 50.28%。这些是事后描述，不能直接把存活差归因于某个具体算子。

## 四处修复及其边界

1. 上下文策略迹 tr 和价值迹 ctx_el 均为 int16，延迟结算去掉对当拍非零投影的依赖，包含换运动胞、空盘和趟终清迹。c1 的门控缺陷可独立复现。旧战斗流中一些末盘仍有信标，且未发现更早的非零上下文，旧版全部失败不能归于单一门控。
2. 当前截面独立量距取代未来中线误差。末端有分流隔板、有限半径的可耗尽食盆和真实的阻尼端壁。训练和留出使用两类接触，轴向低速推门与横向柔顺卸栓。相同姿态下一张固定线性矩阵不能一拍解全四种剪切配置。D160 的无分裂个体却在 18,646 次捕获中最终释放 18,523 次，重复接触足以绕过一拍约束。
3. 远信标宽 1,024 刻度，默认驻留 68 拍。主组每活拍平均运动胞为 1.113 / 1.138，静默胞为 0.011 / 0.016。在合格首过中，单机和六人场合计有 56 趟长窗写入，56 趟保持到近带，4 趟读到同一远源，0 趟在该读入时有非零残差。16 份主组基因均保留四个非零投影，13 簇没有实际分裂，至少 7 簇的首分裂条件从感觉量程上已不可达。详见[上界与实测](../results/fast_track/embodied_cell_evolution/development_d162_20261214_c2/score/reach.csv)。
4. 工程夹具从受精卵和零增益开始，每生四段、三次换律。实际 b 和 c 间至少 37 个无信标动作，末 c 后 7–10 拍连续无信标且 ctx 为零。各段末 16 趟合计 256/256，切到即时迹后 126/256。夹具从 4,320 组配置中选定，给出了正交信标投影，未给转向极性。额外 128 个种子为 8,090/8,192，最差一段 2/16。单机留出 tuned 在 147,633 次无信标且 ctx 为零的末盘支付中，147,362 次实际改变增益。主组仅 9/137,979。手工网格与夹具能利用延迟迹，主组的同史禁延迟切除无显著净损失。

持续安逸场 1,536 生均只用一胞零边。第 1、10、12 簇全部早亡，复杂与安逸的两项结构配对分母不全。复杂转安逸有实际回收，但未证明回收改善净盈余。五区段留出的 C 使用第三套物理和信标相位，二元异或出口极性回到 A。地形说明原写 9 个中间空白步，扣除接触拍后下限为 8，验收线为 7。详见 [D162 机制账本](../results/fast_track/embodied_cell_evolution/development_d162_20261214_c2/MECHANISM.md)。

## 冻结与复核

- [D159 预登记](../results/fast_track/embodied_cell_evolution/development_d159_20261214_c2/HOLDOUT.md)与[物理单测](../results/fast_track/embodied_cell_evolution/development_d159_20261214_c2/REPORT.md)记录 102 项检查及双端探针。DNA 144 B，持久私池 2,000 B。两个架构主入口均为零栈帧、零寄存器溢出，私池使用显式设备内存。
- [D160 训练账本](../results/fast_track/embodied_cell_evolution/development_d160_20261214_c2/REPORT.md)包含 402,653,184 次计分出生及 4 条三端金丝雀，共核 1,024 代。定位到分裂条件的选择压力，未引入能力奖励。
- [D161 校准](../results/fast_track/embodied_cell_evolution/development_d161_20261214_c2/REPORT.md)每簇 32,768 行，先封存 [FROZEN.json](../results/fast_track/embodied_cell_evolution/development_d161_20261214_c2/FROZEN.json)、[c2.i8](../results/fast_track/embodied_cell_evolution/development_d161_20261214_c2/c2.i8) 和 [零依赖观察器](../results/fast_track/embodied_cell_evolution/development_d161_20261214_c2/observer/cmg2_shadow.py)，再实现终验地形。
- [D162 凭据](../results/fast_track/embodied_cell_evolution/development_d162_20261214_c2/RECEIPTS.md)记录两卡重叠簇和 30 线程 C++17 全池抽检。104,569,344 个位置中有 53,546,816 次实际出力。86 字段、2,000 B 全池及 128 条独立观察器实流均零差异。旧目录只比较登记指纹，未重扫历史数据。

在仓库根执行下列命令。依赖和验证范围见[代码说明](../fast_track/embodied_cell_evolution/development/cmg2/README.md)与[离线脚本](../fast_track/embodied_cell_evolution/development/cmg2/recheck_c2.py)。

```bash
python -Bu fast_track/embodied_cell_evolution/development/cmg2/recheck_c2.py --full --readonly
```

本批次停在 D162。当前证据支持保留局部延迟信用作为可执行原语和受阻制动与松弛的组合。未据此宣布自发形成长程记忆、主动缩编有效或三维迁移成功。
