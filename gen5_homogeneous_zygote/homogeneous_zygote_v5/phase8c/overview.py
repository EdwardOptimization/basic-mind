"""Offline figure generated only from sealed aggregate tables."""
import csv,io,math,json,xml.etree.ElementTree as ET
from html import escape
from pin import OUT
def figure(tables):
    data=list(csv.DictReader(io.StringIO(tables['surface.csv'])))
    g=json.loads(tables['graduation.json'])
    summary=json.loads(tables['summary.json'])
    controls=list(csv.DictReader(io.StringIO(tables['mechanisms.csv'])))
    grid={(r['arm'],int(r['mode']),int(r['cap'])):r for r in data}
    c=[1,4,16,64,128,256]
    def values(tag,zone,field):return [float(grid[tag,zone,k][field]) for k in c]
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1480" height="1132" viewBox="0 0 1480 1132" role="img" aria-labelledby="title desc">',
         '<title id="title">Phase 8C 冻结 DNA 容量实验</title>',
         '<desc id="desc">两臂的平均净盈余表、深礁开壳曲线、实存规模曲线与配对竞技结果。数据来自核心矩阵。</desc>']
    navy='#132c40';muted='#456174';teal='#006961';orange='#a74619';white='#fff';line='#d6dee2'
    def rect(x,y,w,h,col,rx=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}" rx="{rx}"/>')
    def txt(x,y,v,size=18,color=navy,bold=0,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="DejaVu Sans, Noto Sans CJK SC, Noto Serif CJK SC, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(v))}</text>')
    def segment(x,y,X,Y,col=line,w=1):
        out.append(f'<path d="M {x},{y} L {X},{Y}" stroke="{col}" stroke-width="{w}" fill="none"/>')
    def heat(m):
        z=min(1,m/hi)
        return '#%02x%02x%02x'%tuple(round(a+(b-a)*z) for a,b in zip((237,244,245),(6,67,95)))
    rect(0,0,1480,1132,'#f5f7f7')
    rect(0,0,1480,145,navy)
    txt(44,38,'V5     /     PHASE 8C       ·       80 B DNA     /     768 TICKS',17,'#92dfd5',1)
    txt(44,90,'冻结同一份 DNA，放宽容量后能多获得多少能量？',36,white,1)
    txt(44,124,'每格 256 个未见世界。横向只改变容量上限，纵向改变生境。两臂使用同一组种子。',18,'#d4e4eb')
    txt(1432,55,'全部 Holm 检验',17,'#cce0e6',0,'end')
    txt(1432,106,str(g['holm_hits'])+' / '+str(g['family']),38,white,1,'end')
    hi=max(float(q['R']) for q in data) or 1.
    names=['W0  荒漠','W1  浅滩','W2  三谱','W3  六谱','W4  深礁']
    for x,tag,col,title in [(40,'B',teal,'Natural-B  ·  自然混养'),(750,'A',orange,'MultiScale-A  ·  多尺度选育')]:
        rect(x,167,690,373,white,12)
        rect(x+20,187,5,25,col)
        txt(x+36,207,title,23,col,1)
        txt(x+664,206,'平均净盈余 R',17,muted,0,'end')
        txt(x+20,248,'容量上限',16,muted)
        for j,k in enumerate(c):txt(x+168+91*j,248,k,17,muted,1,'middle')
        for i,label in enumerate(names):
            y=260+49*i
            txt(x+18,y+29,label,17,navy,1)
            for j,v in enumerate(values(tag,i,'R')):
                h=x+168+91*j
                rect(h-44,y,88,45,heat(v),4)
                txt(h,y+29,f'{v:,.0f}',17,white if v/hi>.56 else navy,1,'middle')
        txt(x+20,526,'同一色阶，颜色越深表示盈余越高。数值取整。',15,muted)
    rect(40,562,1400,334,white,12)
    txt(64,602,'实存规模与开壳表现',23,navy,1)
    for x,col,label in [(892,teal,'Natural-B'),(1114,orange,'MultiScale-A')]:
        segment(x,594,x+40,594,col,4)
        txt(x+50,601,label,18,col,1)
    for chart in range(3):
        x=123+chart*460;w=374;top=673;bt=833
        title=['上限 256 时的全程平均胞数','W3 · 每生开壳数','W4 · 每生开壳数'][chart]
        txt(x+w/2,644,title,19,navy,1,'middle')
        labels=['W0','W1','W2','W3','W4'] if not chart else c
        xy=[0,.25,.5,.75,1] if not chart else [math.log2(v)/8 for v in c]
        curves=[]
        for tag in ('B','A'):
            curves.append([values(tag,z,'whole_n')[-1] for z in range(5)] if chart==0 else values(tag,2+chart,'hard'))
        high=max(1,math.ceil(max(map(max,curves))/(40 if not chart else 1)))*(40 if not chart else 1)
        for h in range(5):
            y=bt-(bt-top)*h/4
            segment(x,y,x+w,y)
            txt(x-14,y+6,f'{high*h/4:g}',15,muted,0,'end')
        for j,v in enumerate(labels):txt(x+w*xy[j],861,v,16,muted,0,'middle')
        for curve,col in zip(curves,(teal,orange)):
            pts=[(round(x+w*a,2),round(bt-(bt-top)*v/high,2)) for a,v in zip(xy,curve)]
            for (a,b),(A,B) in zip(pts,pts[1:]):segment(a,b,A,B,col,3)
            for a,b in pts:out.append(f'<circle cx="{a}" cy="{b}" r="4.5" fill="{col}" stroke="white" stroke-width="1"/>')
        txt(x+w/2,885,'生境 · 死后按零胞计' if not chart else '容量上限 · 对数刻度',14,muted,0,'middle')
    rect(40,920,1400,135,white,12)
    duel=summary['duel_mean_R']
    for i,(label,a,b) in enumerate([('同场 2 对 2 · 换座后人均 R',*duel)]+[
             (cap,*[float(next(k['R'] for k in controls if k['name']==arm and k['panel']==key))
                    for arm in ('Natural-B','MultiScale-A')])
             for cap,key in [('单机同世界 · 人均 R','solo'),('四人同对手 · 焦点 R','pvp')]]):
        x=66+460*i
        txt(x,958,label,18,muted,1)
        txt(x,1013,f'B  {a:,.0f}',26,teal,1);txt(x+190,1013,f'A  {b:,.0f}',26,orange,1)
        if i<2:segment(x+427,940,x+427,1033)
    txt(42,1095,'竞技与机制面板各 128 个配对世界。两个深礁的 16 → 64 → 256 跃升另用合计 896 对检验。统计判定见 tests.csv。',17,muted)
    out.append('</svg>')
    return '\n'.join(out)+'\n'
def render():
    return figure({p.name:p.read_text() for p in (OUT/'score').iterdir()})
def verify():
    text=render()
    assert text==(OUT/'overview.svg').read_text()
    ET.fromstring(text)
if __name__=='__main__':
    with (OUT/'overview.svg').open('x') as f:f.write(render())
    verify()
