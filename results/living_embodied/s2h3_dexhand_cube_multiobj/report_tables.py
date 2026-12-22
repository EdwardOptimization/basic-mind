import runtime,csv,json,numpy as np
from pathlib import Path
def read(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def get(name):return json.loads(Path('results/'+name+'.json').read_text())
def save(name,rows):
    with open('results/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def tab(header,rows):
    return '\n'.join(['| '+' | '.join(str(s) for s in r)+' |' for r in [header,['---']*len(header),*rows]])+'\n'
def f(v):return f'{float(v):.4f}'
def pct(v):return f'{float(v):.2%}'
def p(v):return f'{float(v):.3g}'
S={(r['arm'],int(r['hand']),r['object'],int(r['capacity']),r['mode'],r['scope']):r for r in read('summary')}
R={(r['arm'],int(r['hand'])):r for r in read('recovery')}
T={(r['object'],int(r['hand']),r['scope'],r['metric'],r['contrast']):r for r in read('paired_holm')}
C='RoundedCube';B='UnseenBlock'
def s(a,n=0,o=C,k='All',cap=16,mode='Full'):return S[a,n,o,cap,mode,k]
def kp(r):return f(r['K'])+' / '+pct(r['pass'])
def contrast(o,n,k,tag,scope='All'):return T[o,n,scope,k,tag]
A='ABCD';hands=[0,16,20,24]
def name(n):return f'Hand{n}' if n else '三手'
def tables():
    out=[]
    y=np.array([float(r['score']) for r in read('evolution')]).reshape(120,4,2)
    out.append('## 训练与选冠\n\n群体适应度对两重复等权。四臂在各自训练域计分，课程间的直接比较见共同盲考。\n')
    out.append(tab(['代',*A],[[i,*map(f,y[i-1].mean(1))] for i in [1,20,40,60,80,100,120]]))
    u=get('selection');origin=np.load('raw/evolution.npz')['origin']
    data=[]
    for i,a in enumerate(A):
        c=u['ids'][i]
        g,j=origin[i,c//4]
        label=['80 代均值','100 代均值','120 代均值',f'第 {g} 代个体 {j}'][c%4]
        data.append([a,c//4+1,label,f(u['scores'][i][c]),f(max(u['scores'][i][0:4])),f(max(u['scores'][i][4:8]))])
    out.append(tab(['臂','重复','胜出候选','健康均分','重复 1 最佳','重复 2 最佳'],data))
    out.append('## 圆角方块的 14 态纯读\n\n每格为有符号 K / 严格通过率。每个手型每臂 32 个终点，各自克隆 14 次。三手等权汇总。\n')
    out.append(tab(['臂','手','14 态','±X','±Y','±Z','8 对角'],[[a,name(n),*[kp(s(a,n,k=k)) for k in ['All','X','Y','Z','Diagonal']]] for n in hands for a in A]))
    out.append(tab(['臂','初学 K','快访 K','纯读留掌','三轴覆盖','六向覆盖','发生换面','换面且严格通过'],[[a,f(r['Kfirst']),f(r['Kfast']),*[pct(r[k]) for k in ['U','three','six','face_change','pass_flip']]] for a in A for r in [s(a)]]))
    out.append('三轴覆盖要求同一终点的 X、Y、Z 各至少一个符号通过，六向覆盖要求全部正负方向通过。换面作为补充观测，要求 4 秒全程留掌，且先后出现两个不同朝上的面，面法向竖直分量 ≥ 0.9。绕竖直轴的目标可以通过而不换面，摇摆也可能换面。两项同时成立仍不能证明精确完成指定角度的翻面。\n')
    out.append('## 跨物体迁移\n\n各格为 14 态 K / 严格通过率，全程不重训。\n')
    out.append(tab(['臂','手','球','方块','胶囊','90 g 棱块'],[[a,name(n),*[kp(s(a,n,o)) for o in ['Sphere',C,'CapsuleObj',B]]] for n in hands for a in A]))
    out.append('课程效应按同一盲考种子计算 [(C−A)+(D−B)]/2。正值有利于多形。下表和全文的校正值都属于同一个 Holm 家族。\n')
    out.append(tab(['物体','手','指标','对比','均差','原始 p','校正 p'],[[label,name(n),k,tag,f(r['mean']),p(r['p_exact']),p(r['p_holm'])] for o,n,label in [(C,0,'方块'),(B,24,'棱块')] for k in ['K','pass'] for tag in ['C-A','D-B','Multi-Sphere','Trunk-Flat','interaction'] for r in [contrast(o,n,k,tag)]]))
    out.append('## 持续断肌腱与接回\n\n下表均为 K 或 K 的差。禁塑分支与可塑分支共享伤前完整状态，恢复量为伤后 20–30 秒减 0–10 秒。差中差为可塑恢复量减禁塑恢复量。最后一列检验差中差。\n')
    out.append(tab(['臂','手','健康','早','中','晚','恢复量','禁塑恢复量','差中差','接回后末段','校正 p'],[[a,name(n),*[f(r[k]) for k in ['healthy','early','mid','late','recovery_30s','NP_recovery_30s','did','repair2']],p(contrast(C,n,'did',a,'Cut')['p_holm'])] for n in hands for a in A for r in [R[a,n]]]))
    out.append('只凭晚段高于早段无法归因于可塑性，禁塑支仍有传感归一化和内部动力学。两支相同的接回过程另外记录于 recovery.csv。此设计未加入无伤时间趋势支。\n')
    out.append('## 圆角方块扩容与因果对照\n\n三手等权的 14 态纯读 K。M=0 仅供有主干的 B、D。独立禁塑对照从生命起冻结权重，反目标仅颠倒控制器指令，双倍单位同步缩放输入角速度和指令，均对真实目标计分。\n')
    out.append(tab(['臂','M0','M4','M8','M16','M32','禁塑','反目标','双倍单位'],[[a,*[f(s(a,cap=i)['K']) if i or a in 'BD' else '—' for i in [0,4,8,16,32]],*[f(s(a,mode=k)['K']) for k in ['NoPlastic','WrongTarget','DoubleScale']]] for a in A]))
    out.append(tab(['臂','K 对比','均差','校正 p'],[[a,tag,f(r['mean']),p(r['p_holm'])] for a in A for tag in [a+' M32-M16',a+'-NoPlastic',a+'-WrongTarget',a+'-DoubleScale'] for r in [contrast(C,0,'K',tag)]]))
    return '\n'.join(out)
if __name__=='__main__':print(tables())
