from tables import *
def fmt(x):return '无定义' if x is None else f'{x:.3f}'
def main():
 evo,sim,a=audit();dev=read('results/dev_summary.csv')
 L=[];line=L.append
 g1,g2=a['gate1'],a['gate2']
 v=lambda k:(g1|g2)[k]['value']
 d=lambda k,arm=arms[0]:numeric(dev,arm,k)
 title='完成正式检验' if a['formal_lives'] else '止于开发预门'
 line('# E1b-Warp ｜ '+title)
 line(f"\nRTX 5080 完成 **131,072 条训练生命**，共 48.50 亿物理子步。冻结的 {a['bytes']} B DNA 在标准 C++ 双前膝开发集的纯突触均速为 **{v('pure_mean'):.2f} mm/s**，相对 Explore-Frozen 为 {v('vs_frozen'):+.2f}，相对 L1e-HandRef 为 {v('vs_hand'):+.2f}。追踪增益 {v('gain'):+.2f} mm/s。")
 failed=[k for k,r in (g1|g2).items() if not r['passed']]
 if failed:line('\n未通过 '+ '、'.join(failed)+'。未运行正式种子或未见双后膝，未执行 Holm 检验。不得据此推断正式显著性或后膝泛化。')
 line('\n![E1b-Warp](figures/e1b_warp_gpu_engine.png)')
 line('\n## 实测吞吐\n')
 line('批量 | 纯物理 M 子步/s（范围） | 全闭环 M 子步/s | 185 s 生命/s | 闭环 / CPU 参考 | 闭环 / 纯物理 | 其他计算 PID')
 line('---:|---:|---:|---:|---:|---:|---')
 for r in a['speed']:line("{B} | {phys:.3f} ({low:.3f}–{high:.3f}) | {loop:.3f} | {life:.2f} | {ratio:.2f}× | {retain:.1%} | {other}".format(**r))
 empty=[r for r in read('results/speed_bench.csv') if r['kind']=='empty_10s']
 if empty:line(f"\n训练期 54 代在批次开始时检测到 PID 1652585，该进程自行退出。基准期间另有 PID 1664833，1024 全闭环开始时未检测到、结束时在场，8192 情况相反。负载按各计时段首尾采样。无其他计算 PID 时 B=8192 补测 {float(empty[0]['seconds']):.2f} s，纯物理 {float(empty[0]['physics_sps'])/1e6:.3f} M 子步/s。")
 else:line(f"\n收尾查询其他计算 PID 为 {a['last_gpu_check']['other_pids']}。未获得空卡窗口，未将共卡值外推为空卡性能。")
 line(f"""
CPU 30 线程的 1.58 M 子步/s 为用户提供的纯物理参考，未在并行 CPU 任务期间重跑。表中比值跨硬件、精度和工作负载。每档纯物理为零控制站立、预热后 3 × 768 拍的中位数及范围。完整闭环预热后重置，从健康到修复同步计时 9250 拍，每档一次，包含 CUDA Graph 回放和同步，排除建模、编译、初始化和末端导出。生命吞吐取实际完成数除以用时。两项的姿态和接触分布不同，比值不能单独归因为学习开销。Warp 分配池峰值 {a['peak_pool_MiB']:.1f} MiB，未计驱动和库工作区。负载与计时原值见 [speed_bench.csv](results/speed_bench.csv)。

## 零微调迁移

正漂移表示 Warp 高于 CPU。匹配同一 DNA、相同目标序列、天气和 OU 创新、相同 330 秒窗。速度单位 mm/s，storm_on 为每生命风暴激活拍数。追踪行重复使用相同 8 颗种子，共 5 个检查点，不按 40 颗独立种子解释。

分组 | 指标 | 对数 | GPU 均值 | CPU 均值 | 平均漂移 | MAE | RMSE | Pearson r
---|---|---:|---:|---:|---:|---:|---:|---:""")
 for r in a['sim2sim']:
  line(f"{r['split']} | {r['metric']} | {r['n']} | "+' | '.join(fmt(r[k]) for k in ('gpu_mean','cpu_mean','delta','mae','rmse','pearson')))
 ds=[r for r in sim if r['split']=='dev']
 worst=max(ds,key=lambda r:abs(r['drift_pure_v']))
 discord=sum((r['warp_storm_on']>0)!=(r['cpu_storm_on']>0) for r in ds)
 line(f"""
开发风暴误醒 GPU {sum(r['warp_storm_on']>0 for r in ds)}/8、CPU {sum(r['cpu_storm_on']>0 for r in ds)}/8，二值不一致 {discord}/8。常量相关无定义。开发 pure_v 最大绝对偏差出现在种子 {worst['seed']}，漂移 {worst['drift_pure_v']:+.2f} mm/s。逐对数据见 [sim2sim.csv](results/sim2sim.csv)。8 对样本只能描述此次迁移。以标准 C++ 的结果判门。

训练种子 1..16 首拍动作和 qpos 的跨引擎最大绝对差为 {a['first_action_max']:.3g}、{a['first_qpos_max']:.3g}。首拍接近不能保证长时接触轨迹一致。训练日志有 {a['solver_limit_log_lines']} 行迭代上限提示（并非发生次数统计），另有 1 行线搜索达到 50 次上限的提示。两端均保留 XML 的 12 次上限，未通过调参消除。浮点精度、并行归约、接触求解及策略反馈均可能影响漂移，本实验未分离各因素。

## 规模与选择

代 | 累积训练生命 | Warp 185 s 纯速 | Warp 330 s 纯速 | C++ 330 s 纯速
---:|---:|---:|---:|---:""")
 for r in evo[::16]:line('{generation} | {training_lives:,} | {track185_pure:.2f} | {warp330_pure:.2f} | {cpu330_pure:.2f}'.format(**r))
 line(f"""
[逐代曲线](results/evolution.csv) 每代记录中心在 17..24 的短生命结果。每 16 代存下中心并做标准 C++ 长生命复测，演化完成后统一在 GPU 重放长生命。追踪集不参加排序。Gen-0 中心与 16 份独立随机先验均值是不同统计量。64 代训练批累计 {a['train_seconds']:.1f} 秒，含同时追踪的世界，平均 {131072/a['train_seconds']:.2f} 条训练生命/s。训练翻倒比例 {np.mean([r['train_fall'] for r in evo[1:]]):.2%}，平均每代完全可行候选占 {np.mean([r['train_feasible'] for r in evo[1:]]):.2%}。不同代训练场景构成不同，只用固定追踪集比较学习走势。一次演化轨迹无法建立规模因果律。

- 128 对镜像候选，每代同一组 8 颗不放回抽样的 CRN 种子。训练的伤型按种子固定，双前、单膝及对角，质量与惯量同比变化并扰动摩擦。未训练双后膝组合。
- 按健康更新拍、风暴误醒拍、未翻生命超时拍的平均和取 log1p，越低越优。同级按损伤净进展米数加 0.05 × 首次翻倒前直立秒数排序。翻倒继续运行，未设回撤罚项。中心以连续居中的秩效用驱动 ClipUp，动量 0.85、步长 0.095、限速 0.19，64 次均更新。可行性约束用于排序，任何未达硬门的终选仍止步。
- 52 个 FP32 从零均值、标准差 0.58 的高斯先验抽样，未手工指定学习方向。每个生命以第二隐层 128 维逐拍均值与 CCIPCA 估计 3 个分量，前 60 s 在线形成基底后冻结。前两投影的四个符号组合取 top-2，按分数加权。4 槽 × 8 输出 × 4 输入，每突触两个隐态，OU 为独立探索状态。共享 4 隐单元网络对探索与两隐态同步反号作奇对称化，连续预测惊奇度调制速率，局部输入含标量进展减移动基线。没有手写奖励乘资格迹的替代更新。感知门仍有低速及预测偏差持续阈值，另有固定分槽、探针和限幅。零规则仅指突触更新方向由 DNA 给出，不能解释为整个系统没有工程设计。
- 逐拍 actor/pred、Q、调制、突触、环境与统计均在 GPU，使用 FP32 cuBLAS 及自编 CUDA 核。每世界 nconmax=12、njmax=48。随机流预先生成并常驻，主机发起图回放，每代边界取回汇总、执行 PGPE 和写盘。无逐拍主机数据往返。CPU 版共用 core.h 和出生权重，使用标准 MuJoCo 4.2.0 FP64 物理，每拍 4 个子步，坏膝 gear=0、阻尼 10，逐子步检查广义驱动力矩。
- 指定环境无 PyTorch。weights.py 在校验 warm.pt 后按存储布局提取参数。L1e-HandRef 仅隔离进程调用原 Gate、Stream、离线基底及原网络，反序列化接口用同一读取器适配。它保留原探索过程，纯窗清零探索并停更。其余臂不加载这些文件。主臂与 Explore-Frozen 共享 OU 创新，RandomDNA 按种子独立抽先验。Birth 全程固定出生输出。

## 开发预门

臂 | 健康 | early | late | pure | pure 中位 | 风暴误醒生命 | 翻倒 | 控制 p99 最大 ms | 含物理 p99 最大 ms
---|---:|---:|---:|---:|---:|---:|---:|---:|---:""")
 for arm in arms:
  z=lambda k:d(k,arm)
  line(arm+' | '+' | '.join(f'{z(k).mean():.2f}' for k in names[:1]+names[2:5])+f" | {np.median(z('pure_v')):.2f} | {np.count_nonzero(z('storm_on'))} | {int(z('fall').sum())} | {z('p99_ms').max():.4f} | {z('total_p99_ms').max():.4f}")
 line(f"""
EvoDNA 最大控制 p99 为 {v("p99_ms"):.4f} ms，含物理最大 p99 为 {a["evo_max_total_ms"]:.4f} ms。对照中 L1e-HandRef 含物理最大 p99 达 {a["dev_max_total_ms"]:.4f} ms，超过 0.2 ms。若对所有臂整拍执行该限制，未满足。控制 p99 包含前向、在线计算与学习，另计整拍。HandRef 整拍包含 Python 环境、原参考实现及审计开销。预门延迟针对终选臂控制器。每条标准生命 16500 拍，后 30 s 修复。late 含末 30 s 的纯探针。Gen-0 先验纯速 {a['prior_mean']:.3f}，终选追踪均速 {a['validation_mean']:.3f}。逐种结果见 [dev_summary.csv](results/dev_summary.csv)。

门 | 项目 | 实测 | 判据 | 通过
---|---|---:|---|---""")
 for j,gate in enumerate((g1,g2),1):
  for k,r in gate.items():line(f"{j} | {k} | {r['value']:.6g} | {r['op']} {r['threshold']} | "+('是' if r['passed'] else '否'))
 if a['formal_lives']:
  line('\n## 正式结果\n')
  for r in read('results/contrasts.csv'):line('- '+str(r))
 line(f"""
## 结果解读

1. 健康速度的均值漂移只有 +2.26 mm/s，逐种相关为 0.755。纯探针的逐种相关降至 −0.269，GPU 高估 18.56 mm/s。种子 106 的纯速从 Warp 的 +19.83 变为 C++ 的 −95.10 mm/s。在本批中，健康状态的吻合不足以保证伤后学习表现可迁移。
2. 追踪集第 48 代的 330 s GPU 纯速为 27.19，标准 C++ 同代仅 0.70。终选在两端的追踪均值均未达到 29.27。开发纯速 8 颗中有 5 颗绝对值低于 1，且 0 颗达到 40。即使完全排除最差一颗，其余 7 颗也只有 {np.mean(np.sort(d("pure_v"))[1:]):.2f} mm/s。这个结果无法单靠一个离群值或迁移偏差解释。
3. 目标累计损伤期净进展与直立时间，学习期可借助探索。开发中 EvoDNA 相对初期未爬升，纯速虽高于禁写对照，仍低于配对随机 DNA 和手工参考。当前证据不支持演化已找到可迁移的有效突触学习规则。没有对基底、门控和优化器做因果消融，无法据此锁定单一失败原因。

## 存证

[协议](LOCK.md) 与 raw/protocol.sha256 在实验前锁定。终选 raw/evo_dna_warp.npz 为 {a['archive_bytes']} B，SHA-256 为 `{a['dna_sha256']}`。每代原始数据、标准评测逐拍轨迹与计时保存在 raw/。运行 `/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python -B verify.py` 核查镜像采样、选择、ClipUp、冻结、时窗和预门，再运行 `sha256sum -c checksums.sha256`。退出 2 表示完整性校验通过且预门止步，退出 0 表示完整正式评测通过校验，其他非零表示校验故障。""")
 Path('REPORT.md').write_text('\n'.join(L))
if __name__=='__main__':main()
