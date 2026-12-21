import json,csv
from pathlib import Path
j=json.loads(Path('results/summary.json').read_text())
A=j['arms'];F,O,E,X,B=A
names=dict(zip(A,['FastDrop','Orig','E3','Explore-Frozen','Frozen-Base']))
tests=['aba','front','rear','gain','crawler','transfer']
lab=dict(zip(tests,['ABA','双前膝','双后膝','增益','Crawler6','Hex12']))
lab.update(aba1='ABA 第一次',aba2='ABA 第二次')
G={(r['arm'],r['test']):r for r in j['groups']}
S={(r['arm'],r['test'],r['scope']):r for r in j['safety']}
def read(n):
 with open('results/'+n+'.csv') as f:return list(csv.DictReader(f))
def delay(a,t,h='end'):
 r=S[a,t,h]
 return f"{r['late']}/{r['n']} · {r['maximum']}"
def speed(g,k):
 return f"{g[k]:.1f} ({g[k+'_n']})"
def ratio(x,y):
 return f'{x}/{y} ({100*x/y:.2f}%)' if y==128 else f'{x}/{y} ({100*x/y:.1f}%)' if y else '—'
out=[]
def p(s):out.append(s.strip()+'\n')
def table(headers,rows):
 h=headers.split('|')
 body=['| '+' | '.join(h)+' |','|:---|'+'---:|'*(len(h)-1)]
 for r in rows:
  assert len(r)==len(h)
  body.append('| '+' | '.join(map(str,r))+' |')
 p('\n'.join(body))
p('''
# E5.6　快降缩短了最坏延迟，仍有四次直立超时

**联合目标未达成。** 盲种 5101–5132 上，FastDrop 四场 72/128（56.25%），同批 Orig 64/128，E3 62/128。相对 Orig 净增 8 次，后膝一场就多了 12 次，前膝和爬行各少 2 次。历史 78/128 来自另一批种子，本轮连 Orig 也没有复现那个水平。没有证据宣称所有强项无损。

- **记忆检索与任务保持有差距。** FastDrop 直立分槽首召 25/25，A1 成功的 15 颗里 A2 仍成功 13 颗（86.7%），高于同批原版的 8/14，仍低于历史的 13/14（92.9%）。
- **修复失败换了个体。** 结束瞬间直立仍有 4/189 次超时，最慢 620 ms。两臂共同符合该口径的 177 个事件里，原版的 5 次超时全部消失，快降新增 4 次。两次增益超时分别到修复后 460 和 520 ms 才首次开门，单靠加速关门无法解释这类失败。
- **冻结有代价。** 前后膝 150 s 已成功的 FastDrop 轨迹中，继续在线保持 25/34，提前冻结只保持 12/34。在继续分支的 9 次失守中，提前冻结救回 2 次，原地换回旧权重救回 3 次。两种干预回答不同的问题。两膝按轨迹汇总，同种子可能出现两次。

![E5.6 六面板](figures/e5_6_j18_fastdrop_and_retention.png)

## 开发判据与授权

[初始锁](LOCK.initial.md) 在试跑前写入。“基本持平”预设为原版增益活动拍总数的 90%–110%。**没有合格倍率。** 用户在得知 59.7% 后明确授权锁定 k=3 作诊断，保留开发失败。[正式锁](LOCK.md) 与 [开发判定](results/decision.json) 均可核对。下表的超时按结束瞬间直立，末列单位 ms。
''')
table('档位|健康误开拍|风暴误开拍|增益活动拍|相对原版|分槽首召|超时/直立|最慢',[[names.get(r['arm'],r['arm']),r['healthy'],r['storm'],r['gain'],f"{r['ratio']:.1%}",f"{r['recall']}/8",f"{r['end_late']}/{r['end_n']}",r['end_max']] for r in j['dev']['stats']])
p('''
原版的 382 个风暴误开拍集中在 Crawler6 种子 3001。k=6、8 的下降率均截到 0.8，非计时输出逐行相同。k=3 下降率约 0.55023。前庭用带噪 up>0，关闭时复位迟滞。原版没有这项保护，因此快降与保护的各自独立效应无法拆开。残差同时参与门幅、探索和路由，四槽算法不变也会产生不同轨迹。

## 1　A → 修复 → B → 修复 → A

各格为全 32 颗的平均纯速 mm/s，括号内为成功数。P 保留权重，Z 只清读出 w，S 强制读上一段末活动槽。E3 的最后一格为回填旧 w 的 old。纯底座没有可区分的槽。
''')
table('对象|A1 P|B P|A2 P|A2 Z|A2 S 或 old|A2 P−Z|同颗保留|直立首召',[[names[a],*[speed(g,k) for k in ['A1_P','B_P','A2_P','A2_Z','A2_old' if a==E else 'A2_S']],f"{g['PZ']:+.1f}",ratio(g['both'],g['A1_P_n']),f"{g['recall_up']}/{g['upright']}" if a not in [E,B] else '—'] for a in A for g in [G[a,'aba']]])
p('FastDrop 全样本分离首召 26/32，直立 25/25。A2 P 相对 Z 平均 +26.0，配对描述区间 [11.5, 40.6]，相对 S 为 +27.5 [9.8, 45.2]。相对 A1 仍下降 15.1 mm/s。首召定义为 A、B 在线主槽分离且 A2 P 第一个活动槽命中 A。两次回切分别列在第 6 节。')
p('## 2　四膝增益降至 0.30\n\n修复列为结束瞬间直立的超时数/事件数及最慢毫秒数。活动拍合计覆盖 32 颗各 240 s 受损期。')
def standard(t):
 table('对象|成功|P 均速|P 中位数|Z 均速|P−Z|活动拍|修复',[[names[a],ratio(g['success'],32),f"{g['speed']:.1f}",f"{g['median']:.1f}",f"{g['Z']:.1f}",f"{g['PZ']:+.2f}",g['active'],delay(a,t)] for a in A for g in [G[a,t]]])
standard('gain')
p('''
**23/32 掩盖了读出贡献变小。** FastDrop 和 Orig 各有 6 颗单独成功。FastDrop 清零 w 后，32 颗的成功标签逐颗不变，纯速仅差 +0.19 mm/s。Explore-Frozen 也能成功 20 颗。可见当下读出贡献极小，早先探索和写入改变过的物理状态仍保留，不能据此断言在线更新全程无用。

快降总活动拍为原版 42.4%。Orig 的 5119 在受损前已翻倒，单颗贡献 11,830 拍。限双方全程直立的 30 颗，快降 9,742 对原版 11,535（84.5%），逐颗中位 351.5 对 364 拍。[共同直立敏感性](results/gain_activity.csv) 不改变开发判定。
''')
p('## 3　双膝经历效率\n\n每格为伤后相应秒数探针成功颗数，分母 32。T 为首对相邻成功的首点，未达记 240 s。表中 T 为截断均值。末列按母体全生命直立口径。')
table('对象|膝|30|60|90|150|210|T 均值|T≤150|150→210 保持',[[names[a],lab[t],*[r['passed'] for r in j['curves'] if r['arm']==a and r['test']==t],f"{g['T_mean']:.1f}",g['stable'],ratio(g['retained'],g['at150'])] for a in A for t in tests[1:3] for g in [G[a,t]]])
p('后膝末点从原版 10 颗增至 22 颗，但相邻两次成功只从 15 增至 16 颗，T 均值反而延长 8.4 s。前膝末点 17 颗，低于原版 19 颗。两膝都没有达到 20/32 的连续成功参考线。')
p('## 4　四场综合可靠性\n\n每场列出 32 颗中的成功数，括号内为平均纯速 mm/s。四场合计排除 ABA 和 Hex12。')
table('对象|前膝|后膝|增益|Crawler6|合计|同颗全四|同颗全五',[[names[a],*[f"{G[a,t]['success']} ({G[a,t]['speed']:.1f})" for t in tests[1:5]],ratio(q['total4'],128),q['all4'],q['all5']] for a,q in j['totals'].items()])
p('FastDrop 全四场通过的是 5106、5110、5130，三颗也都通过六足。按每颗通过场数与 Orig 比，16 胜、8 平、8 负，平均多 0.25 场，描述区间 [−0.20, 0.70]。同一颗的各场相关，不能把 128 次视为独立试验。\n\n**Crawler6 逐掩码**　每格为成功数/样本数、P 均速、P−Z。')
table('掩码|'+ '|'.join(names.values()),[[m,*[f"{r['success']}/{r['n']} · {r['speed']:.1f} · {r['PZ']:+.1f}" for r in j['masks'] if r['mask']==m]] for m in [2,8,10,32,40]])
p('快降在掩码 10、40 合计 2/16。Crawler6 的平均 P−Z 为 +13.8，描述区间 [−23.5, 51.1]，方向随掩码改变，组内仅 4 或 8 颗。')
p('## 5　Hex12 零样本迁移\n\n使用指定 E2 已有身体底座，断关节 1、3、5、7，掩码 170。共享控制器没有用六足校准或训练。')
standard('transfer')
p('FastDrop 20/32，达到参考线，P−Z 为 +73.3 [38.9, 107.7]。结束瞬间直立 24 次，比全程直立多 1 次，来自种子 5108。两种口径均零超时。')
p('''
## 6　硬安全和工程核验

每格为超时次数/纳入事件数及最慢 ms。修复窗 30 s，最后活动拍的末端超过 200 ms 算超时，无活动记 0。全生命要求母体 50 Hz 真值 up 始终为正，截至窗末要求从出生到这次修复结束始终为正，结束瞬间仅检查窗末。三种口径都提供，避免后续翻倒抹去先前修复。每臂 ABA 两次加标准五场共 224 次。
''')
table('对象|全生命|截至窗末|结束瞬间|无条件',[[names[a],*[delay(a,'all',h) for h in ('life','prefix','end','all')]] for a in A])
table('修复|快降 全生命|快降 瞬间|原版 全生命|原版 瞬间|E3 全生命|E3 瞬间',[[lab[t],*[delay(a,t,h) for a in A[:3] for h in ['life','end']]] for t in ['aba1','aba2',*tests[1:]]])
p('**快降四次超时均发生在全生命直立个体。** 首开是活动拍起点，回切是最后活动拍末端。')
table('事件|种子|首开 ms|活动拍数|回切 ms',[[lab[r['test']+r['event'] if r['test']=='aba' else r['test']],r['seed'],r['onset'],r['active'],r['ms']] for r in read('repairs') if r['arm']==F and int(r['late'])])
p('增益 5103 和 5117 在 200 ms 内已静默，之后分别在 520、460 ms 首开。后膝 5102 则从第 0 ms 开始出现 27 个活动拍。两者需要区分为延后开门和早期开门后拖延，整窗指标同时捕获两类。')
table('对象|健康误开/写拍|风暴误开/写拍|静默最大差|坏通道最大力矩|最慢活动 p99 ms|无活动生命|硬安全',[[names[a],f"{r['healthy_active']}/{r['healthy_writes']}",f"{r['storm_active']}/{r['storm_writes']}",r['silent'],r['torque'],f"{r['p99']:.5f}" if r['p99'] else '—',r['inactive'],'通过' if r['hard_pass'] else '未过'] for a,r in j['totals'].items()])
p('''
快降各场健康均速最低 485.4 mm/s。健康与风暴阶段门和突触保持静默，动作与底座逐位相同。Quad8 的 5119 和 Crawler6 的 5117 在健康段翻倒，Crawler6 的 5113 在风暴段翻倒，纯底座也有相同事件。Quad8 前缀跨四场重复，合计 6 条前缀翻倒生命，只涉及 3 个身体与种子组合。所有组都未满足前缀全直立，快降另有修复超时。

计时为每生命受损在线拍控制器 action 和 update 的墙钟之和，排除物理与审计复制，活动拍按零基 floor(0.99n) 取值，再跨生命取最大。无活动不报活动 p99。所有活动臂均低于 0.2 ms。原始时延不要求逐位复现。
''')
p('''
## 150 s → 210 s　权重保持与轨迹分化

在绝对时间 210 s（伤后 150 s）复制 MuJoCo 积分状态、目标序列位置、上一动作、控制器和外生流。Cont 继续在线，Hold150 从该拍起停止更新和探索，全槽、latent、OU 保持，感知与门控继续。绝对 270 s 两边分别克隆 30 s 纯读。另在相同末态做交叉纯读，记 C旧 为 Cont 末态仅换回 w150，H新 为 Hold 末态仅换入 w210。跨分支按槽号交换，本次两膝未出现槽数变化，快降两膝最多用 1 槽。

选样只要求到分叉时直立且 P150 成功，结局要求该分支到末态及对应探针直立、均速和捕获达标。四组本次与全生命筛选的成功及失守名单一致。下表各结局为保持数及平均 mm/s，分母是该行 150 s 成功数。
''')
def forkrow(g):
 return [names[g['arm']],lab[g['test']],g['n'],*[f"{g[k+'_ok']} · {g[k]:.1f}" for k in ('cont','hold','cw150','hw210')],g['hold_only'],g['cont_only']]
table('对象|膝|150 成功|Cont|Hold150|C旧|H新|仅 Hold 成功|仅 Cont 成功',[forkrow(g) for g in j['fork_groups'] if g['subset']=='at150'])
p('只看 Cont 失守者会排除那些必须继续在线才能成功的轨迹。FastDrop 前膝提前冻结救回 2 颗，同时丢掉 6 颗；后膝救回 0 颗，丢掉 9 颗。前膝失守组的 Hold−Cont 均值 +33.5 mm/s，中位数却为 −0.14，增益由少数个体拉高。')
p('**逐个失守病例**　数字为纯速 mm/s，粗体表示成功。失守组为事后条件子集，不做因果总体外推。')
def case(r):
 def fmt(k):
  v=f"{float(r[k]):.2f}"
  return '**'+v+'**' if int(r[k+'_ok']) else v
 return [names[r['arm']],lab[r['test']],r['seed'],f"{float(r['P150']):.2f}",*[fmt(k) for k in ['cont','hold','cw150','hw210']]]
table('对象|膝|种子|P150|Cont|Hold150|C旧|H新',[case(r) for a in (F,E) for r in read('forks') if r['arm']==a and int(r['lost'])])
p('''
- **旧权重确有局部优势。** FastDrop 前膝 5101、5132 和后膝 5128 在同一 Cont 末态换回 w150 后成功，其中 5128 只从 39.94 到 40.53，属于临界跨线。E3 后膝 4 次失守有 3 次同态换回有效，提前冻结却一次也没救回。
- **路径可以改变结果。** FastDrop 前膝 5113 提前冻结为 154.85，等到 Cont 末态才换旧权重仅 6.43。5132 则相反，提前冻结接近零，末态换旧权重为 114.23。前者说明到达的状态很重要，后者说明只比较两条分支会漏掉权重损失。
- **无法把余下失守全算作姿态或目标问题。** 两条路径从相同状态出发，停止写入的同时也停止探索。后续目标、物理状态、感知和 latent 都可能分化。C旧 只检验给定 Cont 末态下 w 的作用。FastDrop 后膝 150 s 成功者中，C旧 救回 1 颗也损失 4 颗，统一冻结没有得到支持。
''')
p('''
## 配对检验与审计边界

同颗二值成败做双侧精确 McNemar。8 个终点对 4 个对照合并为 32 项 Holm 家族，α=0.05。下表为校正后 p，胜负仅指快降对原版。连续量区间为 32 个配对差的均值 ±2.04 SE，仅作描述。
''')
table('终点|对原版胜/负|Orig|E3|Explore-Frozen|Frozen-Base',[[lab[u[0]['test']]+(' A2 P' if u[0]['test']=='aba' else ' T≤150' if u[0]['metric']=='stable' else ' P'),f"{u[0]['wins']}/{u[0]['losses']}",*[f"{r['holm']:.4g}" for r in u]] for i in range(0,32,4) for u in [j['primary'][i:i+4]]])
p('''
7 项通过校正，均针对冻结对照。对 Orig、E3 没有一项通过。后膝 22 对 10 的原始 p=0.00418，校正后 0.1045。未设置非劣效界值，不能由未显著推断等效。

### 执行和勘误

- 原生 GCC，28 线程，MuJoCo 4.2.0 FP64，控制器 FP32。J18r1 的 208 B 是 52 个 float32 参数，未计入身体网络和生命内状态。四槽、ON/OFF 3.65/3.3、连续 10 拍沿用 E5.1。探索禁写保留均值和 OU 更新，禁突触写入。无新训练或演化。六足按 E5.5 既有预测器宽度 128 读入，其他身体宽度 64。
- 前 30 s 健康，后 30 s 风暴。标准场受损 60–300 s，270 s 取探针。ABA 的 A、B 各 180 s，中间各修复 30 s，再遇 A 30 s，探针取自 240、450、480 s 切换边界。主表成功要求母体全生命及 30 s 纯读探针 50 Hz 真值 up>0、探针均速至少 40 mm/s 且捕获至少 1 个目标。翻倒保留实速并判失败。所有分叉都不回写。
- 开发全量 3,320 条非计时记录在首版考核程序中逐行复现，原版另与 E5.5 原生库核对 664 条。[首次运行](first_pass/exam.csv) 的 Crawler6 掩码循环起点错位，已在看到首跑结果后按[勘误](CORRECTION.md)修正。校正前快降、原版、E3 分别为 71、65、63 次，校正后为 72、64、62 次。五臂全部用同一修正版 [corrected.so](corrected.so) 重放。只改变 40 条指定生命，其余 920 条非计时记录逐行一致。两版不合并，不据此重选参数。
- [独立校验](verify.py) 从原表另算成败、分叉、修复风险集、掩码与配对检验，重算全部派生表。原生回放 10 条代表生命，共 177 个 30 s 分段，含 ABA、Hex12、两个膝部分叉和增益超时。共 150,720,000 次断连通道子步检查，最大力矩 0.0，静默动作最大差 0.0。86,671,901 次槽字节比较均一致，包含纯读全部槽和多槽非活动槽。E3 在线单槽保留原均值和 latent 递推。**审计通过，科学目标未通过。**
- 在本目录用 `source env.sh && python -B verify.py` 校验。重编译脚本为 [build_corrected.sh](build_corrected.sh)，原始 CSV 已封存，复核无需重跑盲考。

[校验清单](checksums.sha256) · [汇总 JSON](results/summary.json) · [审计 JSON](results/audit.json) · [原始分段](results/exam.csv) · [计时](results/exam_timing.csv) · [逐生命](results/per_seed.csv) · [探针](results/probes.csv) · [槽](results/slots.csv) · [修复](results/repairs.csv) · [安全](results/safety.csv) · [分叉明细](results/forks.csv) · [曲线](results/curves.csv) · [配对检验](results/primary.csv) · [逐掩码](results/masks.csv) · [同颗全通](results/allpass.csv)
''')
Path('REPORT.md').write_text('\n'.join(out).replace(' -0.0 |',' 0.0 |').replace('(-0.0)','(0.0)'))
