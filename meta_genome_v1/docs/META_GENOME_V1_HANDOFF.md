# Meta-Genome v1 结项与三维移交

2026-12-13 · [North Star 2.0](NORTH_STAR_V2_DIGITAL_GENOME.md) · [离线查看 16 组差值](META_GENOME_V1_EVIDENCE.html) · [D116](../results/fast_track/embodied_cell_evolution/development_d116_20261213_1405/REPORT.md) · [复算与证据链](../results/fast_track/embodied_cell_evolution/development_d116_20261213_1405/REPLAY.md)

**通过 3/4 项硬判据，7/8 个预定方向。封存待命。** 学到的 200 字节局部程序能从一次动作一次后果，迁移到两个动作合得一个后果的隐藏解锁。完整程序值得作为三维仿真的候选。尚无一项算子在 MuJoCo 中通过本批检验，不建议整套接管控制。

| [预定判据](../results/fast_track/embodied_cell_evolution/development_d113_20261213_1309/HOLDOUT.md) | 终验结果 |
|---|---|
| ① 优于三个对照，通过 | 每次尝试净收益 9.059，较 tuned 高 1.419，较同构初值高 4.601，较 sham 高 4.875 |
| ② 优于六族 repeat24，未通过 | 12/16 组为正，均值 +0.922，联合下界 −0.136，校正 p = 0.183。只重复稳定族的 loop24 均值也达到 9.071 |
| ③ 有用的试探与危险抑制，通过 | 突变时从同一历史撤去试探，128 次内解锁的世界从 4,404 降为 53。保留试探平均早 47.00 次发现，窗口净收益高 1.036。额外危险抑制少受伤 0.775 个百分点，但全程每次净收益损失 2.105 |
| ④ 逐位复核，通过 | 5080 和 A100 各将 5.54 亿个动作与独立标量实现逐字段直接比对。跨卡核对逐尝试记录和 128 块全字段摘要，空目录重放一致 |

**恢复仍弱。** 原规律回来后 128 次平均净收益 5.582，突变前为 14.126。v1 的全程受伤率 1.936%，tuned 为 1.794%。危险抑制的有效性相对于删除该通路的自身对照，不能解释为比手工程序更安全。试探方向和基于次数的可用幅度是给定的，学得的强度允许降至零。

## 三维团队可以带走什么

| 处理 | 固定骨架或学得部分 | 留出域的依据 |
|---|---|---|
| 可复用执行与测试接口 | 接触脉冲计时、空拍不更新、两个待结算的局部资格、未选动作不入账、字节上限与无内容重置 | [D113](../results/fast_track/embodied_cell_evolution/development_d113_20261213_1309/REPORT.md) 检查空拍不变和内存守恒。跨空拍清除资格损失 9.551 分，清除同时影响待结算节点保护 |
| 优先做三维对照 | 两个上游响应进入后生单元，四隐单元加直连，允许换出 | 清空响应损失 3.371，单去混合损失 0.750，去隐层损失 0.930，禁止换出损失 1.436 |
| 拆开评估 | 试探和受伤抑制两路输出 | 功能分别通过。保留现有力学保护，单独记录碰撞和任务收益 |
| 暂不设为默认 | 感觉可靠性掩码、学得的换出次序、新生许可、更新幅度及四次后定型 | 等权感觉高 0.562，年龄换出高 0.390。限制十二条只损失 0.051，区间跨零。出生即 16 B 高 0.210 |

除四条硬判据外，局部消融只作描述性比较，见[全部区间](../results/fast_track/embodied_cell_evolution/development_d116_20261213_1405/PAIRS.md)。[D107](../results/fast_track/embodied_cell_evolution/development_d107_20261213_1226/REPORT.md) 的触感强度压缩与 v1 的动作更新余量压缩对象不同。不能凭同样的 22 → 16 B 当成跨域复验。

## 文件与边界

[下载离线观察器、16 份权重和自检样本](../results/fast_track/embodied_cell_evolution/development_d115_20261213_1335/meta_genome_v1_observer.zip) · [接口说明](../results/fast_track/embodied_cell_evolution/development_d115_20261213_1335/observer/README.md) · [冻结清单](../results/fast_track/embodied_cell_evolution/development_d115_20261213_1335/release.json) · [归档核对](EMBODIED_CONTACT_ARCHIVES_20261213.jsonl)

解压后在包内运行 `python mg1_shadow.py`。第零号在终验前指定。观察器只给建议，实际动作不匹配即丢弃待结算项。接入三维仿真仍需标定三次 24 位读数、六个离散选项与后果刻度。未改动三维项目。

[D114](../results/fast_track/embodied_cell_evolution/development_d114_20261213_1329/REPORT.md) 训练合计 5,798 亿次决策。[D115](../results/fast_track/embodied_cell_evolution/development_d115_20261213_1335/REPORT.md) 在单动作开发世界从 1,517 种手工设定中选 tuned。训练时新世界与重复组的平局随机数不同，终验同世界所有程序配对。仅一个结构留出域，独立单位为 16 组，完整身体对象 604 B。尚未检验百倍展开、跨两种身体经验减半、实时防损、睡眠后保持或同预算 VLA 对抗。

原 H100 在 D112 后从服务端清单消失。未发出停止或释放指令。替代会话 `bm-cell-a100` 保留。D116 为本批终点。
