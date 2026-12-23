from pathlib import Path
import csv,numpy as np
rows=[r for r in csv.DictReader(open('results/summary.csv')) if r['seed']=='all']
labels={'quad':'Quad8','crawler':'Crawler6','hex':'Hex12'}
def table(labels_text,keys,B=False):
    print('| 身体 | 臂 | '+' | '.join(labels_text.split())+' |')
    print('|---|---|'+'---:|'*len(keys.split()))
    for r in rows:
        if B and r['arm']!='B':continue
        def fmt(k):
            if k=='old':return str([28.2,26.4,24.2,25.0,20.8,23.8][rows.index(r)])
            if k.startswith('pct'):return f"{100*float(r[k[3:]]):.1f}%"
            if k in ['Yaw','cos6','ATP','fwd_r','inv_r','jump','pre','post','sham','noplastic']:return f"{float(r[k]):.4f}"
            return f"{float(r[k]):.2f}"
        print('|',labels[r['body']],'|',r['arm'],'|',' | '.join(fmt(k) for k in keys.split()),'|')
    print()
print('''# B4 纯身体线｜速度提高，仍未实现高速奔跑或稳定自愈

**最清楚的收益是姿态控制。** 三种身体上，B 的平均蹲低达 51–56 mm，直立落地条件下的峰值抬升指标为 28–32 mm。两项均高于 A，六个对比的全局 Holm 校正 p 均小于 0.000001。B 的速度相对 B3b 有描述性提高，但分别进化的 A 与 B 之间没有检出速度差异，坡度下 B 反而更慢。

![B4 六面板](figures/s3_body_b4_high_dynamic_chassis.png)

## 1　完整身体读出

原生 MuJoCo 4.2.0，C++17 FP64，椭圆摩擦锥。每行汇总 3 个独立进化种子 × 32 个配对世界。K 是双向符号对齐后三轴算术均值和非负几何均值按 1∶3 混合的等效速度。偏航折算系数 0.20。K、X、Y、停步 RMS 均为 mm/s，Yaw 为 rad/s。U 是含损伤、接回的 132 秒直立率，ATP 是完整跑动期每通道平均动作平方。''')
table('B3b的K B4的K X Y Yaw cos6 停步RMS U ATP','old K X Y Yaw cos6 stop pctU ATP')
print('''三种身体的 A、B 均值都超过任务提供的 B1 系列约 25–35 mm/s 参考区间。B1 只获准读取 Hex12 XML，未读取其成绩。B3b 数值取自获准的 B3b REPORT.md 腿部表。训练任务、读出时长、直立条件、停步速度维数发生改变，不能据历史对比把增速单独归因于包络。相对投影允许瞬时超过 1，若长期匀速，包络仍会追上速度。

完整读出共 576 条，K 达 100 mm/s 的为 0 条。B 六向各自为正的比例按 Quad8、Crawler6、Hex12 顺序为 94/96、90/96、87/96。B 的 3 秒停步 RMS 低于 50 mm/s 仅 9/288。RMS 包括竖速与折算偏航，不能解读为净平移漂移。停止时意图基底为零，已学反射仍可输出，且读出期间关闭学习。刹停目标未达到。

## 2　姿态与外推

高度相对出生时躯干中心，蹲低为 3 秒平均，非直立时计零。抬升为直立峰高，末 0.5 秒须直立且末子步有向上支撑，否则计零。腾空为跃段无接触子步累计毫秒。共现率指该段既有正抬升又有无接触子步，未要求两者同时发生。''')
table('蹲低mm 抬升mm 腾空ms 共现率 重载K 重载U 坡度K 坡度U','drop lift air_ms pctlift_air_rate heavy pctheavy_U slope pctslope_U')
print('''初始站高包含自然沉降。抬升不直接证明有可重复、按指令触发的完整跳跃，本轮没有平行的中性意图跃段对照。重载只改变躯干质量和惯量，坡度由重力向 +X 偏转 10° 实现，表内扰动 U 取 102 秒。重载损失以 Quad8 和 Hex12 最明显。坡度下 B 相比 A 的 K 在三种身体上均显著更低，校正 p 分别约 0.0075、0.0280、0.000044。

## 3　断肢与接回

每段 30 秒，早晚各 15 秒且方向顺序相同。断肢切断两个执行器传动并设阻尼 10，保留肢体质量与碰撞，接回恢复原传动和阻尼。冻结对照从断肢起保留相同噪声输入，禁用学习直至结束。DiD 为可塑组晚减早，再减冻结组晚减早，单位 mm/s。''')
for k,title in [('inj','断肢'),('re','接回')]:
    print('### '+title+'\n')
    table('可塑早 可塑晚 冻结早 冻结晚 DiD',' '.join(k+s for s in ('_early','_late','_no_early','_no_late','_DiD')))
print('''两臂在三种身体的断肢和接回 DiD 均未通过多重校正。以 B 的 Quad8 为例，受损后可塑组晚期速度提高约 5.93 mm/s，而冻结组提高约 6.36 mm/s。仅看晚期速度会高估学习效果。接回比较包含先前损伤期累积的状态差异。

## 4　B 镜像诊断与因果对照

相关取童年后半段。惊讶探针保持断肢前后意图及可塑性一致，前后各取 50 tick，假手术保留肢体。净跳变扣除假手术变化。最右四列为完整读出 K。''')
table('fwd_r inv_r 断前 断后 假术后 净跳变 NoPlastic WrongIntent DoubleScale MirrorOff','fwd_r inv_r pre post sham jump noplastic wrong double off',True)
print('''前向和逆向相关为正，但受控惊讶净跳变在三种身体上均显著为负。固定 B DNA 关闭镜像使 K 显著下降，而独立进化的 A 与 B 的 K 对比校正 p 均为 1。前者说明现有 B 依赖镜像。后者未显示镜像架构有速度优势。NoPlastic 保留探索、禁止学习，WrongIntent 从读出起反转三轴并交换蹲跃。DoubleScale 将四速度、关节速度与高度差同时加倍，全部盲测 B 指标与普通条件逐位相同。

## 5　证据与复核范围

- 每身体每盲种子先平均 3 个进化重复，再做双侧精确配对 Wilcoxon，去零、中秩，66 项统一 Holm 校正。推断只覆盖固定冠军在新世界的差异。[完整统计](results/paired_holm.csv) · [分冠军数据](results/summary.csv)
- [先验](PRIORS_LEDGER.md)和[初锁](LOCK.initial.md)记录 80 个参数、Gate 0、选优规则与检验族。两项尺度参数替代旧的前向权重范数调制。生来为零的是可塑连接。没有预写动作模板。控制器使用躯干高度、世界速度和约束力代理，并未验证真实传感器条件。
- 5080 训练每线 384×4 世界×2 身体×100 代，共 2321.8 秒。训练使用 FP32 金字塔摩擦锥。500 tick 锁定输入的控制器动作差异在初检与冻结后均小于 1e-5，不能推及跨物理求解器轨迹相等。两次置换、双倍尺度、外部信号测试的最大误差均为 0。[冻结记录](LOCK.md) · [放盲记录](UNSEAL.md)
- 在本目录运行 `source env.sh && "$P" verify.py`。重编原生及 CUDA 源码，复核锁、每一条原生选优和盲测的逐子步状态及力矩摘要、控制量、终态和指标。盲测共检查 44,928,000 个断肢执行器子步。以存档分身体适应度独立重建全部 600 次更新，不重跑 GPU 群体物理。另用完整秩和分布核对统计。[验证日志](results/verify.log)
''')
