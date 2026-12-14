# Meta-Genome v7 · D139–D142 交接

2026-12-14 · **核验通过，研究目标未通过。** 48 项预登记检验过 14 项，双战场对手检验过 5/14。主组找到了通过多细胞选择动作、利用非热量接触和在环境简化时节省维护费的方法。16 份主程序在正式战斗中合计 209,149 次分裂，**建边 0 次**。不能将本批 DNA 作为已经验证的长程工作记忆或化学通信模块移交三维主线。

## 两场共同试题

单位为寿终净繁殖盈余卡/生。单机主组全体均值 13,732.83，六人 4,479.75。下表只取主组与 tuned 实际同场的出生，故六人一栏主组均值有别。

|战场|主组|tuned-v7|差值|胜簇|同时下界|校正 p|
|---|---:|---:|---:|---:|---:|---:|
|单机|13,732.83|8,742.72|+4,990.11|13/16|−433.83|0.27173|
|六人|4,541.24|2,550.69|+1,990.55|12/16|−350.73|0.44019|

两场均通过对 blank 与 sham 的检验，六人另过 unicell。主组在两场的平均 R 都低于禁突触、同谱与单树突选育组。相对于各自独立选育对手的均值差不能当作切除同一机制的因果效应。

## 有证据支持的部分

- **终身分裂及多个细胞参与运动选择。** 同史首趟后禁分裂损失 7,223.75 / 2,457.98 卡，限为单个工作位损失 8,674.13 / 3,302.06 卡。两项在两个场地均通过。
- **由 DNA 编码非热量接触目标。** 四个目标共同归零损失 5,403.70 / 1,916.23 卡，校正 p 为 0.02783 / 0.03882。未做单字节切除。所有主程序都把安全退回估得高于静止，但进死路再退出及中间停留至少消耗 53.47% / 57.02% 的动作。局部目标不能兑换热量。
- **安逸期的细胞回收。** 切换后完整体比禁回收组平均少维护 86.92 B 细胞体，R 多 70.61 卡，生存集合相同。没有可验证的突触回收。工程固定池为 1,604 B，DNA 为 180 B，未缩短设备实际分配的池。

## 没有成立的部分

多细胞的 11 个簇都把信号写门偏置演化到低于 −32，超过所有局部表达可以补偿的范围。另 5 簇没有分裂。切断传输、改单输入、冻结和打乱配体或屏蔽静默投射的收益差均为 0，缺少干预对象。抹平 GRN 也没有显著损失。合成测试确认四路整合可解异或，真实主程序未走通该路径。

第五层 b 与 c 同读为 0/17,583、0/12,291。可观测的相反 b 配对合计正确率 29.77% / 28.48%，两场均缺 2 个完整簇，登记检验未通过。这些描述比率与 D138 的 30.50% / 32.21% 分母和地形不同。全部静止中发生在退回点的占比从历史的 73.31% / 74.49% 变为 5.90% / 6.07%，退回点自身静止率为 0.308% / 0.221%。动作更多并不保证探索更有效。

## 执行与保全

计分严格使用所有出生的 R 总和，死亡和未回本均为零。D140 计分出生 805,306,368 次。两卡按 84 / 44 分担并共同核四条金丝雀，本机 30 线程核对 1,024 个代次。D141 每簇 32,768 行手工表。D142 两卡共同核第 0 簇，预登记 51,004,800 个位置的 48 字段和 1,604 B 全池零差异，约占计划位置 1.895%。观察器复核 128 条终验流。核验范围限预定样本。开封后只修正最小间隔的验数断言，第四层贫路使合格路径下限为 26 拍。原始计分与判据不变。

- [预登记](../results/fast_track/embodied_cell_evolution/development_d139_20261214_v7/HOLDOUT.md) · [工程门](../results/fast_track/embodied_cell_evolution/development_d139_20261214_v7/REPORT.md) · [选育收据](../results/fast_track/embodied_cell_evolution/development_d140_20261214_v7/REPORT.md)
- [手工校准与冻结](../results/fast_track/embodied_cell_evolution/development_d141_20261214_v7/REPORT.md) · [部署清单](../results/fast_track/embodied_cell_evolution/development_d141_20261214_v7/FROZEN.json) · [零第三方依赖观察器](../results/fast_track/embodied_cell_evolution/development_d141_20261214_v7/observer/mg7_shadow.py)
- [终验报告](../results/fast_track/embodied_cell_evolution/development_d142_20261214_v7/REPORT.md) · [机制追踪](../results/fast_track/embodied_cell_evolution/development_d142_20261214_v7/MECHANISM.md) · [执行与勘误](../results/fast_track/embodied_cell_evolution/development_d142_20261214_v7/RECEIPTS.md)
- [判据表](../results/fast_track/embodied_cell_evolution/development_d142_20261214_v7/score/gates.csv) · [逐簇统计](../results/fast_track/embodied_cell_evolution/development_d142_20261214_v7/score/tests.json) · [源码与核验入口](../fast_track/embodied_cell_evolution/development/mg7/README.md)

从仓库根目录只读复算，无需新开世界或调用 GPU。

```bash
python -B fast_track/embodied_cell_evolution/development/mg7/recheck7.py
```

本次工作止于 D142。未改三维线或 D113–D138。保留 bm-cell-a100，不启动下一轮。
