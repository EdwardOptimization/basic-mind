from table import *
def tab(head,rows):
 print('|'+head+'|')
 print('|:---|'+'---:|'*head.count('|'))
 for row in rows:print('|'+ '|'.join(map(str,row))+'|')
 print()
def sig(x,scale=1):return f"{x['mean']*scale:+.1f} [{x['lo']*scale:+.1f}, {x['hi']*scale:+.1f}]"
def trip(r):return f"{r['mean']:.2f} / {r['median']:.2f} / {r['success']}"
def fundamental():
 tab('任务|固定开门|连环境扰动也归零|原 E3 门控',[[n]+[trip(oracle(t,m)) for m in ['pure','still','gated']] for t,n in zip(['front','rear','crawler40','crawler32'],['双前膝','双后膝','Crawler6 · 40','Crawler6 · 32'])])
def fmt(a,t):
 r=grp(a,t);return f"{r['success']} ({pct(r['rate'])})"
def perf(arms):
 tab('臂|分母/场|前|后|增益|三腿|四场合计|前 T≤150|后 T≤150',[[a,grp(a,'front')['n'],*[fmt(a,t) for t in tests],f"{sum(grp(a,t)['success'] for t in tests)}/{4*grp(a,'front')['n']}",*[curve(a,t)['T150'] for t in tests[:2]]] for a in arms])
def retention(arms):
 tab('臂|膝|30|60|90|150|210|保持|丢失|新增|T≤150',[[a,'前' if t=='front' else '后',*[curve(a,t,i)['success'] for i in [30,60,90,150,210]],f"{r['held']}/{r['at150']} ({pct(r['retention'])})" if r['at150'] else '—',r['lost'],r['new'],r['T150']] for a in arms for t in tests[:2] for r in [curve(a,t)]])
def masks(arms):
 tab('臂|2|8|10|32|40',[[a,*[f"{r['success']}/{r['n']} · {r['falls']}" for j in [2,8,10,32,40] for r in [mask(a,j)]]] for a in arms])
def effects():
 tab('指标（百分点）|NP 主效应|Cons 主效应|交互',[[label,*[sig(eff(t,l,k),100) for l in ['NP','Cons','interaction']]] for k,ts,n in [('success',['all']+tests,['四场','前','后','增益','三腿']),('learn',tests[:2],['前 T≤150','后 T≤150']),('both',tests[:2],['前两点均过','后两点均过'])] for t,label in zip(ts,n)])
 print('四场三项双侧精确 p 依次为 '+'、'.join(f"{eff('all',l)['p_two']:.5f}" for l in ['NP','Cons','interaction'])+'。\n')
 tab('与 E3 配对|胜/平/负（种子）|成功率差，百分点|单侧 p|Holm p',[[r['arm'],f"{r['wins']}/{r['ties']}/{r['losses']}",sig(r,100),f"{r['p']:.5f}",f"{r['holm']:.5f}" if r['holm']!=None else '单份冠军'] for r in stats['paired']])
def pz(arms):
 tab('P−Z (mm/s)|前|后|增益|三腿',[[a,*[f"{grp(a,t)['PZ']:+.2f}" for t in tests]] for a in arms])
def safe(arms):
 tab('臂|健康 Q/C|前缀翻倒|健康/风暴开门|写入/动作差|修复最慢 前/后/增益 ms|直立最慢 ms|超时 全/直立|无活动|活动/全拍 p99 ms',[
 [a,f"{r['front_health']:.1f}/{r['crawler_health']:.1f}",r['prefix_fall'],f"{r['awake']}/{r['storm']}",f"{r['writes']}/{r['diff']}",'/'.join(str(r[t+'_ms']) for t in tests[:3]),r['up_ms'],f"{r['timeouts']}/{r['repairs']} · {r['up_timeouts']}/{r['up_repairs']}",r['no_active'],(f"{r['max99']:.5f}" if r['max99'] else '—')+f" / {r['all99']:.5f}"] for a in arms for r in [safety(a)]])
def mechanism():
 tab('臂|前/后/增益/三腿平均活动拍|前/后/增益/三腿平均 sat|前/后/增益/三腿平均 σ_eff',[[a,*[' / '.join(f"{grp(a,t)[k]:.{d}f}" for t in tests) for k,d in [('active',0),('sat',3),('sigma',3)]]] for a in groups])
def selection():
 tab('冻结 DNA|终选来源|载荷 B|安全罚次|终选分',[[r['arm'],r['origin'],r['bytes'],r['loss'],round(r['fitness'],2)] for r in json.load(open('results/selection.json'))['winners']])
if __name__=='__main__':
 for f in [fundamental,lambda:perf(groups+controls),effects,lambda:retention(groups+controls),lambda:safe(tags+controls),mechanism]:f()
