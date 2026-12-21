from pathlib import Path
import csv,json
S=json.loads(Path('results/summary.json').read_text())
def read(name):
 with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
arms=S['arms']
winner=S['selection']['best'];abbrev=['S1（'+winner[-2:]+'）','J18r1','E3','探索禁写','冻结底座','S1（'+arms[-1][-2:]+'）']
tasks=['aba','front','rear','gain','crawler','transfer']
titles=['ABA','前膝','后膝','增益','爬行','六足']
def label(t):return titles[tasks.index(t)]
def name(a):return abbrev[arms.index(a)]
def group(a,t,scope='groups'):return next(x for x in S[scope] if x['arm']==a and x['test']==t)
def pct(num,den):return f'{num}/{den}（{num/den:.0%}）' if den else '—'
def num(x):return f'{x:.1f}' if x is not None else '—'
def ratio(g):return pct(g['both'],g['A1_P_n'])
def table(header,rr):
 def line(row):return '| '+' | '.join(str(x) for x in row)+' |'
 return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1))]+[line(r) for r in rr])+'\n'
def plain(a,t):return group(a,t)
def repair(q,k='repair1'):
 return f"{q[k+'_max'] if q[k+'_n'] else '—'}（{q[k+'_late']}/{q[k+'_n']}）"
def measure(g,k):return f"{g[k]:.1f} ({g[k+'_n']})"
def iv(q):return f"{q['mean']:+.1f} [{q['lo']:+.1f}, {q['hi']:+.1f}]"
def pair(a,t,k):return next(x for x in S['pairs'] if (x['arm'],x['test'],x['contrast'])==(a,t,k))
def tab_aba():
 lines=[];r=[]
 for a in arms:
  q=group(a,'aba');u=group(a,'aba','upright')
  lines.append([name(a),*[measure(q,k) for k in ['A1_P','B_P','A2_P']],num(q['A2_Z']),num(q.get('A2_S')),num(q['PZ']),ratio(q)])
  r.append([name(a),q['separate'],q['first_joint'],q['joint'],pct(u['first_joint'],u['n']),num(q['first_ms']),q['no_onset'],repair(q),repair(q,'repair2')])
 return table(['对象','A1 P','B P','A2 P','A2 Z','A2 S','A2 P−Z','A1 成功后 A2 仍成功'],lines)+'\n'+table(['对象','分槽','分槽且首召','分槽且主槽召回','直立分槽且首召','首次活动中位 ms','无活动','修复一','修复二'],r)
def tab_task(t):
 lines=[]
 for a in arms:
  g=group(a,t);u=group(a,t,'upright')
  lines.append([name(a),g['success'],f"{g['speed']:.1f} / {g['median']:.1f}",num(g['Z']),iv(pair(a,t,'P-Z')),f"{u.get('success',0)}/{u['n']}",num(u.get('speed')),repair(g),g['repair1_all'],f"{g['p99']:.4f}" if g['inactive']<32 else '—'])
 return table(['对象','过关','P 均 / 中','Z','P−Z [描述区间]','直立过关','直立 P 均','直立修复','全样本最慢','p99 ms'],lines)
def tab_t():
 lines=[]
 for a in arms:
  for t in tasks[1:3]:
   g=group(a,t)
   y=[q['passed'] for q in S['curves'] if q['arm']==a and q['test']==t and q['subset']=='all']
   lines.append([name(a),label(t),*y,f"{g['T_median']:.0f} / {g['T_mean']:.1f}",g['stable'],pct(g['retained'],g['at150'])])
 return table(['对象','场','30','60','90','150','210','截断 T 中 / 均','T≤150','150→210'],lines)
def tab_all():
 lines=[]
 for a in arms:
  result=[]
  for t in tasks[1:5]:
   g=group(a,t)
   result.append(f"{g['success']} · {g['speed']:.1f} / {g['median']:.1f}")
  lines.append([name(a),*result,sum(group(a,t)['success'] for t in tasks[1:5]),S['totals'][a]['all4']])
 return table(['对象','前膝','后膝','增益','爬行','计 /128','四场全通 /32'],lines)
def tab_mask():
 lines=[]
 for m in (10,2,40,32,8):
  cells=[]
  for a in arms:
   q=next(x for x in S['masks'] if x['arm']==a and x['mask']==m)
   cells.append(f"{q['success']}/{q['n']} · {q['speed']:.1f}")
  lines.append([m,*cells])
 return table(['掩码',*abbrev],lines)
def tab_safe():
 lines=[]
 for a in arms:
  gg=[group(a,t) for t in tasks]
  h=[group(a,'aba')['repair2_late'],group(a,'aba')['repair2_n'],group(a,'aba')['repair2_late_all']]
  for i,k in enumerate(['repair1_late','repair1_n','repair1_late_all']):h[i]+=sum(g[k] for g in gg)
  lines.append([name(a),sum(g['falls'] for g in gg),sum(g['awake'] for g in gg),sum(g['storm'] for g in gg),sum(g['prefix_writes'] for g in gg),sum(g['prefix_diff'] for g in gg),f"{h[0]}/{h[1]}",f"{h[2]}/224",f"{max(g['p99'] for g in gg):.4f}" if a!='Frozen-Base' else '—',sum(g['inactive'] for g in gg)])
 main=[]
 for t in tasks:
  g=group('S1',t);u=group('S1',t,'upright')
  main.append([label(t),num(g['healthy']),g['falls'],f"{u.get('success',0)}/{u['n']}",num(u.get('speed')),num(u.get('PZ')),repair(g),g['repair1_all'],f"{g['p99']:.4f}",'✓' if g['safe'] else '✗'])
 return table(['S1','健康均速','翻倒','直立过关','直立 P','直立 P−Z','修复一','全样本最慢一','最慢 p99','安全'],main)+'\n'+table(['对象','翻倒 /192','健康误开拍','风暴误开拍','误写拍','前缀动作差拍','直立超时','全部超时','最慢 p99','无活动生命'],lines)
def tab_holm():
 rows=[]
 for h in S['primary']:
  t=h['test'];k=h['metric'];b=h['control'];p='T' if k=='stable' else 'A2_P' if t=='aba' else 'P'
  rows.append([label(t)+' '+p,name(b),f"{h['S1']} / {h['baseline']}",f"{h['wins']} / {h['losses']}",iv(pair('S1',t,p+' vs '+b)),f"{h['p']:.4g}",f"{h['holm']:.4g}",'✓' if h['significant'] else '—'])
 return table(['终点','对照','过关 S1 / 对照','仅 S1 / 仅对照','连续量配对差 [描述区间]','p','Holm','显著'],rows)
def selection():
 rr=[]
 for q in S['selection']['winners']:
  rr.append([q['arm'],q['origin'],q['loss'],f"{q['fitness']:.4f}",q['bytes'],'是' if q['arm']==winner else '否'])
 return table(['重复','入选来源','训练域终选安全损失','多时域分','DNA 字节','冠军'],rr)
