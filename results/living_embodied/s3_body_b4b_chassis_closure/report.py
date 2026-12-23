from pathlib import Path
import csv,json,numpy as np
def read(f):
 return list(csv.DictReader(open('results/'+f+'.csv')))
rows=[r for r in read('summary') if r['seed']=='all']
old={r['body']:r for r in read('B4_reference') if r['seed']=='all' and r['arm']=='B'}
labels={'quad':'Quad8','crawler':'Crawler6','hex':'Hex12'}
tests={(r['body'],r['endpoint']):float(r['p_Holm']) for r in read('paired_holm')}
def table(head,keys,B=False):
    keys=keys.split()
    assert len(head.split())==len(keys)
    print('| 身体 | 臂 | '+' | '.join(head.split())+' |')
    print('|---|---|'+'---:|'*len(keys))
    for r in rows:
        if B and r['arm']!='B':continue
        name=r['body']
        def fmt(k):
            if k.startswith('@'):return f"{tests[name,k[1:].replace('*',r['arm'])]:.3g}"
            src=old[name] if k.startswith('old_') else r
            k=k.removeprefix('old_')
            if k.startswith('pct'):return f"{100*float(src[k[3:]]):.1f}%"
            if k=='net':return f"{float(r['lift'])-float(r['neutral']):.2f}"
            if k in ['Yaw','cos6','ATP','fwd_r','inv_r','jump','pre','post','sham','noplastic','Yawp','Yawm']:return f"{float(src[k]):.4f}"
            return f'{float(src[k]):.2f}'
        print('|',labels[name],'|',r['arm'],'|',' | '.join(map(fmt,keys)),'|')
    print()
print('# B4b　352 B 多足身体控制器盲测\n')
print(Path('results/conclusion.md').read_text())
print('![六线演化及三体盲测](figures/s3_body_b4b_chassis_closure.png)\n')
print('## 完好运动与制动\n')
print('A 仅脊髓，B 启用双向镜像。各格为三名冠军、每名 32 个配对世界的均值。K 为六向平衡速度，X、Y 和偏航各取正反方向的目标投影均值。线速度和制动 RMS 用 mm/s，偏航用 rad/s。ATP 为归一化动作均方。U 为整生直立比例。\n')
table('K X Y 偏航 cos6 尾2秒 全3秒 U ATP','K X Y Yaw cos6 stop stop_full pctU ATP')
table('X+ X− Y+ Y− 偏航+ 偏航−','Xp Xm Yp Ym Yawp Yawm')
print('## 下蹲和指令抬升\n\n单位 mm。中性轨迹只将跃升窗口的意图改成零。净值为配对平均差，p 为 Holm 校正值。抬升按出生高度计，要求末段直立、有支撑。腾空比例指窗口内至少一个 5 ms 子步无接触，联合比例还要求计分抬升为正。\n')
table('下蹲 跃升 中性 净值 p 腾空比例 联合比例 无接触ms','drop lift neutral net @*/lift-neutral pctair_rate pctlift_air_rate air_ms')
print('## 断传动与复接\n\n断开一肢两执行器，保留被动碰撞，30 秒后恢复传动和阻尼。每格前、后各 15 秒，单位 mm/s。DiD 取 Plastic 后减前，再减 NoHeal 后减前。NoHeal 保留探索，复接时两组已积累不同经历。\n')
for tag,title in [('inj','断开'),('re','复接')]:
 print('### '+title+'\n')
 table('可塑前 可塑后 冻结前 冻结后 DiD p',f'{tag}_early {tag}_late {tag}_no_early {tag}_no_late {tag}_DiD @*/{tag}_DiD')
print('## 外推与历史对照\n\n重载为整生躯干质量和惯量乘 2.5，陡坡在幼年结束时切至 10°。下表 U 取统一 5700 tick 窗口，包括幼年和受损段。坡面 K 受重力滑移影响。\n')
table('平地K 平地U 重载K 重载U 坡面K 坡面U','K pctU_5700 heavy pctheavy_U slope pctslope_U')
print('### 镜像臂与 B4 的历史均值\n\n两代的幼年课表、优化目标和世界样本不同。制动按全 3 秒比较。历史差只作描述，无法单独归因于倾斜反射或振荡器。\n')
table('旧K 新K 旧X 新X 旧制动 新制动 旧蹲 新蹲 旧跃 新跃','old_K K old_X X old_stop stop_full old_drop drop old_lift lift',True)
table('旧重载K 新重载K 旧重载U 新重载U 旧坡K 新坡K 旧坡U 新坡U','old_heavy heavy old_pctheavy_U pctheavy_U old_slope slope old_pctslope_U pctslope_U',True)
print('## 镜像诊断与干预\n\n幼年后半测预测相关。切断前后各取一秒的归一化前向误差，剔除切断当刻，净跳变扣除匹配假切断。\n')
table('前向r 逆向r 切前 切后 假切后 净跳变 p','fwd_r inv_r pre post sham jump @B/jump',True)
table('原K 无可塑 错意图 二倍量纲 关闭镜像 关镜像差p','K noplastic wrong double off @B/K-off',True)
print('完整二倍量纲轨迹的指标逐位相同。无可塑从出生冻结权重，错意图反转运动并交换蹲跃，关闭镜像沿用 B 的遗传参数。\n')
print('## 预注册与核验范围\n')
t=float(np.load('raw/g100.npz')['seconds'])
print(f'RTX 5080、FP32、cone=0，六线各 100 代用时 {t/60:.2f} 分钟。第 26 代解冻更新律。三次开发未过门记录见 dev/，最终脊髓学习率二次项系数 .075。两振荡器共用输入投影、独立循环与泄漏。352 B 只计遗传向量。其余先验见 [账本](PRIORS_LEDGER.md)。\n')
print('初锁、六冠军冻结和开封分别见 [预注册](LOCK.initial.md)、[冠军](LOCK.md)、[开封](UNSEAL.md)。夹具最大动作误差如下。\n')
for f in ['parity','post']:
 j=json.loads(Path('results/'+f+'.json').read_text())
 print('- '+('训练前' if f=='parity' else '冻结后')+'，'+'，'.join(labels[k]+f" {v['parity']:.3g}" for k,v in j.items())+'。')
print('\n先在每个世界平均三条线，n=32。检验条件限于已冻结冠军。双侧精确配对 Wilcoxon 去零并处理并列秩，72 项统一 Holm。详见 [检验表](results/paired_holm.csv)、[分线结果](results/summary.csv)、[演化曲线](results/trajectory.csv)。\n')
print('首次独立核验在 Quad8 盲测重演中断，进程返回 143。保留 [中断日志](results/verify.interrupted.log)，重新检查归档哈希后用原代码从头核验，见 [完整日志](results/verify.log)。\n')
print('在本目录运行 `python3 -B verify.py`，再运行 `sha256sum -c checksums.sha256`。从源重编译，重演 1152 条原生选优和 4608 条盲测轨迹，逐子步核验断开力矩并比较轨迹哈希和指标。GPU 端从每代保存的分身体适应度独立重建 600 次更新，未重演全部 GPU 物理。')
