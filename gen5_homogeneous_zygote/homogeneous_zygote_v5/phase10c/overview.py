"""Deterministic vector summary. Each axis is labelled with measured units."""
import json,csv,math
from html import escape
from pin import OUT

def render():
    def data(path):return json.loads((OUT/path).read_text())
    def rows(name):return list(csv.DictReader((OUT/'score'/(name+'.csv')).read_text().splitlines()))
    h=data('history_audit.json')['panels']
    g=data('score/graduation.json')
    d=data('score/diagnosis.json')
    c=rows('capacity');q=rows('transfer');a=rows('accounting')
    colors=['#006b64','#b2431c']
    ink='#102f41';gray='#455f6a';grid='#ccd9d5';bg='#f7f7ef'
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1060" viewBox="0 0 1440 1060" role="img"><title>10C 潮汐历史窗口、固定外周扩容和双世界迁移</title><rect width="1440" height="1060" fill="{bg}"/>']
    def label(x,y,t,size=18,color=ink,w=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-family="DejaVu Sans, Noto Sans CJK SC, Noto Serif CJK SC, Microsoft YaHei, sans-serif" font-size="{size}" font-weight="{w}">{escape(str(t))}</text>')
    def line(x,y,X,Y,color=grid,w=1):
        out.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{color}" stroke-width="{w}"/>')
    def plot(ox,series,xx,top):
        def px(j):return ox+68+530*j/(len(xx)-1)
        def py(v):return 451-191*v/top
        for i in range(5):
            v=top*i/4;y=py(v)
            label(ox+54,y+5,f'{v/1000:.0f}k',16,gray,400,'end');line(px(0),y,px(len(xx)-1),y)
        for i,t in enumerate(xx):label(px(i),480,t,16,gray,400,'middle')
        for j,(ys,col) in enumerate(zip(series,colors)):
            for i,v in enumerate(ys):
                if i:line(px(i-1),py(ys[i-1]),px(i),py(v),col,3)
                out.append(f'<circle cx="{px(i)}" cy="{py(v)}" r="{6-2*j}" fill="{col}"/>')
    def value(arm,m,cap,key):
        return float(next(r[key] for r in c if r['arm']==arm and r['env']==m and int(r['cap'])==cap))
    label(56,51,'MINIMAL DIGITAL GENOME     /     V5    •    PHASE 10C',17,colors[0],700)
    label(56,108,'长历史的收益能否由额外的内部细胞兑现？',37,ink,700)
    for j,m in enumerate(['T3','T4']):
        x=1114+j*140;line(x,94,x+36,94,colors[j],5);label(x+48,101,m,21,colors[j],700)
    line(56,143,1384,143,ink,2)
    label(56,190,'01    诊断控制器的历史窗口',25,ink,700)
    label(56,225,'每档 1,024 个确认世界，横轴为可用历史拍数。0 表示漂流。',17,gray)
    label(758,190,'02    冻结 DNA_Tidal 的容量曲线',25,ink,700)
    label(758,225,'每档 128 个配对世界。固定 8 束外周，选育上限 16 胞。',17,gray)
    modes=['T3','T4'];caps=[1,4,8,16,64,256,1024]
    ys=[[value('Tidal',m,n,'R') for n in caps] for m in modes]
    top=max(320000,40000*math.ceil(max(map(max,ys))/40000))
    plot(56,[[h[m][k] for k in ['drift','H1','H8','H64','H512']] for m in modes],[0,1,8,64,512],top)
    plot(758,ys,caps,top)
    for i,m in enumerate(modes):
        col=colors[i]
        label(56,523+31*i,f"{m}     8 → 512 拍      {h[m]['H8']:,.0f}  →  {h[m]['H512']:,.0f}     {h[m]['H512']-h[m]['H8']:+,.0f}",18,col,700)
        label(758,523+31*i,f"{m}     16 → 1,024 胞      {ys[i][3]:,.0f}  →  {ys[i][-1]:,.0f}     {ys[i][-1]-ys[i][3]:+,.0f}",18,col,700)
    label(56,596,'两图纵轴为平均净盈余 R（1k = 1,000 卡），横轴等距排档。左图已知身体坐标变换，右图从单胞自行校准。',17,gray)
    line(56,623,1384,623)
    label(56,672,'03    内部胞的配对净贡献',24,ink,700)
    label(758,672,'04    跨世界迁移',24,ink,700)
    label(56,708,'完整体减静默内部胞的 R。星号表示全族 Holm 单侧显著。',17,gray)
    label(758,708,'每格 128 个世界，均从单胞重长至多 16 胞。',17,gray)
    significance={r['name']:r['pass']=='True' for r in rows('gates')}
    for i,m in enumerate(modes):
        label(56,800+i*57,m,20,colors[i],700)
        for j,n in enumerate(caps[4:]):
            x=278+j*184
            if not i:label(x,754,str(n)+' 胞',17,gray,700,'end')
            v=next(float(r['silent_delta']) for r in a if r['mode']==m[1] and r['arm']=='Tidal' and r['cap']==str(n))
            star='*' if significance[f'Tidal.{m}/vs_Silent/{n}'] else ''
            label(x,800+i*57,f'{v:+,.0f}'+star,20,colors[i],700,'end')
    pct=d['mixed_ledger']['all']['tidal_fraction']
    label(56,915,f"Mixed 按 1∶25 折算后，潮汐仍占总计分 {pct:.2%}。",18,gray)
    for j,name in enumerate(['Tidal','Reef','Mixed']):
        x=1050+150*j
        label(x,752,name,18,colors[0],700,'end')
        for i,(m,n) in enumerate([('Tidal',1),('Tidal',4),('Reef',1),('Reef',4)]):
            v=next(float(r['R']) for r in q if r['world']==m and int(r['players'])==n and r['arm']==name)
            y=791+41*i
            if not j:
                line(758,y-27,1366,y-27)
                label(758,y,('潮汐' if m=='Tidal' else '礁区')+(' · 单机' if n==1 else ' · 四人'),18)
            label(x,y,f'{v:,.0f}',19,ink,500,'end')
    line(56,963,1384,963,ink,2)
    label(56,1010,f"二维必经项   {g['required_pass']} / 46         全族 Holm   {g['holm_pass']} / 148        α = 0.05",20,ink,700)
    label(1384,1010,('二维通过' if g['science_conjunction_2d'] else '二维未毕业')+'    ·    三维保持封存',20,colors[0] if g['science_conjunction_2d'] else colors[1],700,'end')
    return '\n'.join(out+['</svg>',''])

if __name__=='__main__':(OUT/'overview.svg').write_text(render())
