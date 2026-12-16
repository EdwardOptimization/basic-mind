"""Rebuild the single-page figure entirely from stored, checked ledgers."""
import json,csv
from html import escape
from pin import OUT

def render():
    def data(path):return json.loads((OUT/path).read_text())
    def rows(name):return list(csv.DictReader((OUT/'score'/(name+'.csv')).read_text().splitlines()))
    h=data('history_audit.json')['panels']
    g=data('score/graduation.json')
    d=data('score/diagnosis.json')['holdout']
    c=rows('capacity')
    a=rows('accounting')
    q=rows('transfer')
    main='#152f40';muted='#526878';teal='#00776d';red='#aa431a';pale='#d3dfdf'
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="1050" viewBox="0 0 1360 1050" role="img"><title>10B 潮汐历史窗口、固定外周扩容和双世界迁移</title><rect width="1360" height="1050" fill="#f8f8f3"/>']
    def label(x,y,t,size=17,color=main,w=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-family="DejaVu Sans, Noto Sans CJK SC, Microsoft YaHei, sans-serif" font-size="{size}" font-weight="{w}">{escape(str(t))}</text>')
    def line(x,y,X,Y,color=pale,w=1):
        out.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{color}" stroke-width="{w}"/>')
    def plot(ox,values,xx,low,high,marks,labels,cols,fmt):
        def px(i):return ox+72+456*i/(len(xx)-1)
        def py(v):return 456-190*(v-low)/(high-low)
        for v in marks:
            y=py(v)
            label(ox+59,y+5,fmt(v),15,muted,400,'end')
            line(px(0),y,px(len(xx)-1),y)
        for i,t in enumerate(xx):label(px(i),485,t,16,muted,400,'middle')
        for name,ys,col in zip(labels,values,cols):
            for i,v in enumerate(ys):
                if i:line(px(i-1),py(ys[i-1]),px(i),py(v),col,3)
                out.append(f'<circle cx="{px(i)}" cy="{py(v)}" r="5" fill="{col}"/>')
            label(px(len(xx)-1)+13,py(ys[-1])+6+(12 if name=="T3" and ox==55 else -10 if name=="T4" and ox==55 else 0),name,17,col,700)
    label(55,49,'DIGITAL GENOME     /     V5     +     10B                                          WORLD–2     /     TIDAL TRANSPORT',16,teal,700)
    label(55,105,'历史信息有价值，扩容未带来显著收益',37,main,700)
    label(55,144,'自由航行诊断的 14 项比较全部通过。冻结 DNA 的选路、学习速度与净盈余均未通过规模检验。',20,muted)
    line(55,171,1300,171,main,2)
    label(55,210,'01    历史窗口与净盈余 R',24,main,700)
    label(55,241,'独立自由游动仪器，每档 4,096 个确认世界。0 为漂流，其余为记忆拍数。',15,muted)
    label(711,210,'02    固定 8 束外周的 DNA_Tidal',24,main,700)
    label(711,241,'各容量同组 64 世界，横轴为细胞上限。训练上限为 16 胞。',15,muted)
    modes=['T3','T4']
    plot(55,[[h[m][k] for k in ['drift','H1','H8','H64','H512']] for m in modes],[0,1,8,64,512],0,320000,[0,80000,160000,240000,320000],modes,[teal,red],lambda x:str(x//1000)+'k')
    caps=[1,4,8,16,64,256,1024]
    ys=[[float(next(r['R'] for r in c if r['arm']=='Tidal' and r['env']==m and int(r['cap'])==n)) for n in caps] for m in modes]
    plot(711,ys,caps,0,200000,[0,50000,100000,150000,200000],modes,[teal,red],lambda x:str(x//1000)+'k')
    for i,m in enumerate(modes):
        col=[teal,red][i]
        label(55,526+30*i,f"{m}      1 → 512 拍      {h[m]['H1']:,.0f}  →  {h[m]['H512']:,.0f}      +{h[m]['H512']-h[m]['H1']:,.0f}",18,col,700)
        label(711,526+30*i,f"{m}      16 → 1,024 胞      {ys[i][3]:,.0f}  →  {ys[i][-1]:,.0f}      −{ys[i][3]-ys[i][-1]:,.0f}",18,col,700)
    label(55,594,'两图横轴均为等距实测档位。左图仪器已知自身坐标变换，右图个体从出生开始学习。纵轴 1k 代表 1,000 卡。',16,muted)
    line(55,621,1300,621)
    label(55,669,'03    16 → 1,024 胞的损失分解',23,main,700)
    label(711,669,'04    冻结 DNA 的跨世界表现',23,main,700)
    label(55,705,'深色为新增组织支出与平均降幅之比，包含合成费和维护费。',16,muted)
    label(711,705,'平均净盈余 R，每格 128 世界。各列均从单胞重长至多 16 胞。',16,muted)
    for i,m in enumerate(modes):
        y=749+54*i
        x=next(float(r['share_rent']) for r in a if r['mode']==m[1] and r['arm']=='Tidal' and r['cap']=='1024')
        label(55,y+6,m,18,main,700)
        line(102,y,507,y,pale,22);line(102,y,102+405*x,y,main,22)
        label(530,y+6,f'{100*x:.2f}%',18,main,700)
    label(55,850,'T3 与 T4 三个大容量档的终态内部相关突触',17,muted)
    label(55,889,f"{d['nonzero_edges']:,} 条非零，至少 {d['changed_min']:,} 条权重已改变",21,teal,700)
    label(55,921,'静默内部胞的 6 项对照均未达到 Holm 显著。',17,muted)
    for j,name in enumerate(['Tidal','Reef','Mixed']):
        x=979+147*j
        label(x,747,name,17,teal,700,'end')
        for i,(m,n) in enumerate([('Tidal',1),('Tidal',4),('Reef',1),('Reef',4)]):
            r=next(float(r['R']) for r in q if r['world']==m and int(r['players'])==n and r['arm']==name)
            y=786+40*i
            if not j:
                line(711,y-28,1298,y-28)
                label(711,y,('潮汐' if m=='Tidal' else '礁区')+(' · 单机' if n==1 else ' · 四人'),18)
            label(x,y,f'{r:,.0f}',19,main,500,'end')
    line(55,951,1300,951,main,2)
    label(55,999,f"二维必经项  {g['required_pass']} / {g['required']}           全族 Holm  {g['holm_pass']} / {g['family']}          α = 0.05",18,main,700)
    label(1300,999,'三维外部域保持封存',19,red,700,'end')
    return '\n'.join(out+['</svg>',''])

if __name__=='__main__':(OUT/'overview.svg').write_text(render())
