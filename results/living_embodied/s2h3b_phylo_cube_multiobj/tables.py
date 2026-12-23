from pipeline import *
def rows(s):return list(csv.DictReader(open('results/'+s+'.csv')))
def num(v):return f'{float(v):z.4f}'
def pct(v):return f'{float(v):.2%}'
def pv(v):return f'{float(v):.3g}'
def tab(title,header,values):
    z=['### '+title,'','| '+' | '.join(header)+' |','|:---|'+'---:|'*(len(header)-1)]
    z+=['| '+' | '.join(map(str,row))+' |' for row in values]
    return '\n'.join(z)+'\n\n'
def setup():
    global data,tests,rec
    data={(r['arm'],int(r['hand']),r['object'],int(r['capacity']),r['mode'],r['scope']):r for r in rows('summary')}
    tests={(r['object'],int(r['hand']),r['scope'],r['metric'],r['contrast']):r for r in rows('paired_holm')}
    rec={(r['arm'],int(r['hand'])):r for r in rows('recovery')}
def case(a,n=0,o=cube,m=16,mode='Full',s='All'):return data[a,n,o,m,mode,s]
def paired(o,n,k,c,s='All'):
    r=tests[o,n,s,k,c]
    return [num(r['mean']),pv(r['p_holm'])]
def appendix():
    setup()
    z='## 附表\n\nZ 表示 H2-D-ZeroShot。合并行按三只手等权。K₃ 是逐生命从六基向计算的平衡分。表中 p 均经全局 Holm 校正。\n\n'
    allhands=[0,*hands]
    def h(n):return n or '合并'
    def label(a,n):return a+' · '+str(h(n))
    z+=tab('健康选冠与独立重复',['臂 · 重复','首代','末五代均值','健康最佳','候选编号'],[[r['arm']+' · '+r['rep'],*[num(r[k]) for k in ['g1','g86_90','health_best']],r['best_id']] for r in rows('repeats')])
    z+=tab('圆角方块的 14 态读出',['臂 · 手','K','K₃','严格','换面','双达标','三轴覆盖','六向覆盖','留掌'],[[label(a,n),num(r['K']),num(r['K3']),*[pct(r[k]) for k in ('pass','face_change','pass_flip','three','six','U')]] for n in allhands for a in arms for r in [case(a,n)]])
    z+=tab('圆角方块各方向严格率',['臂 · 手','+X','−X','+Y','−Y','+Z','−Z','八对角'],[[label(a,n),*[pct(case(a,n,s=s)['pass']) for s in ['+X','-X','+Y','-Y','+Z','-Z','Diagonal']]] for n in allhands for a in arms])
    z+=tab('跨物体 K 与严格率',['臂 · 手','球 K','严格','方块 K','严格','胶囊 K','严格','90 g K','严格'],[[label(a,n),*[f(case(a,n,o)[k]) for o in [*objects,'UnseenBlock'] for k,f in [('K',num),('pass',pct)]]] for n in allhands for a in arms])
    contrasts=['D-C','D-Z','D-B','C-A','B-A','C-Z','Phylo-Cold','Multi-Sphere','interaction']
    z+=tab('圆角方块的配对差',['对比','ΔK','p','Δ严格','p','Δ换面','p','Δ双达标','p'],[[c,*[v for k in ['K','pass','face_change','pass_flip'] for v in paired(cube,0,k,c)]] for c in contrasts])
    z+=tab('四物体配对差和双未见迁移',['场景','对比','ΔK','p','ΔK₃','p','Δ严格','p','Δ对角严格','p'],[[title,c,*[v for k,s in [('K','All'),('K3','All'),('pass','All'),('pass','Diagonal')] for v in paired(o,n,k,c,s)]] for title,o,n in [('球','Sphere',0),('方块',cube,0),('胶囊','CapsuleObj',0),('90 g','UnseenBlock',0),('24 × 90 g','UnseenBlock',24)] for c in (contrasts if n else contrasts[:3])])
    z+=tab('断腱与复接各窗 K',['臂 · 手','健康','伤初','伤中','伤末','禁塑初','禁塑末','差中差','p','接回初','接回末'],[[label(a,n),*[num(r[k]) for k in ('healthy','early','mid','late','NP_early','NP_late','did')],pv(tests[cube,n,'Cut','did',a]['p_holm']),num(r['repair1']),num(r['repair2'])] for n in allhands for a in arms for r in [rec[a,n]]])
    z+=tab('断腱 30 秒内恢复与末窗优势',['臂','可塑恢复','p','禁塑恢复','p','差中差','p','末窗差','p'],[[a,*[v for k in ['recovery_30s','NP_recovery_30s','did','late_gap'] for v in paired(cube,0,k,a,'Cut')]] for a in arms])
    z+=tab('零重训扩容与控制组 K',['臂','M0','M4','M8','M16','M32','禁塑','反目标','双倍尺度'],[[a,*[num(case(a,m=m)['K']) for m in [0,4,8,16,32]],*[num(case(a,mode=i)['K']) for i in ['NoPlastic','WrongTarget','DoubleScale']]] for a in arms])
    z+=tab('扩容与因果对照配对差',['臂','M32−M0','p','全量−禁塑','p','全量−反目标','p','全量−双倍','p'],[[a,*[v for c in [' M32-M0','-NoPlastic','-WrongTarget','-DoubleScale'] for v in paired(cube,0,'K',a+c)]] for a in arms])
    z+=tab('扩容各档的换面率和严格率',['臂',*[v for m in [0,4,8,16,32] for v in [f'M{m} 换面', '严格']]],[[a,*[pct(case(a,m=m)[k]) for m in [0,4,8,16,32] for k in ['face_change','pass']]] for a in arms])
    return z
if __name__=='__main__':print(appendix())
