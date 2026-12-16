"""Generate the fixed-periphery evidence plate only from the sealed 2-D tables."""
import csv,json,html
from pin import OUT
def render():
    s=OUT/'score'
    get=lambda n:json.loads((s/n).read_text())
    csvrows=lambda n:list(csv.DictReader((s/n).read_text().splitlines()))
    wiring=get('wiring.json');g=get('graduation.json')
    rows=csvrows('capacity.csv');rate=csvrows('factorial.csv')
    ink='#172e42';muted='#516879';teal='#00766a';rust='#c24c2c';grey='#d5dfe1'
    buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="810" viewBox="0 0 1260 810" role="img" aria-labelledby="title"><title id="title">V5 Phase 9B 固定外周二维留出</title>', '<rect width="1260" height="810" fill="#f8faf8"/>']
    def text(x,y,msg,size=18,colour=ink,anchor='start',weight=400):
        buf.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{colour}" text-anchor="{anchor}" font-family="DejaVu Sans, Noto Serif CJK SC, sans-serif">{html.escape(str(msg))}</text>')
    def line(x,y,u,v,col=grey,w=1):
        buf.append(f'<path d="M{x} {y} L{u} {v}" stroke="{col}" stroke-width="{w}"/>')
    text(48,44,'V5    /    PHASE 9B      •      2D HOLDOUT',17,teal,weight=700)
    text(48,94,'盈利集中在眼肌对齐的身体，扩容后没有持续增长',36,weight=700)
    text(48,134,'80 B DNA     /     演化上限 16 胞     /     外周 16 感受束     /     一次开封，双复演一致',19,muted)
    text(1210,44,f'必经 {g["required_pass"]} / {g["required"]}     •     外部三域未开启',18,rust,'end',700)
    line(48,158,1212,158)
    text(48,201,'同场比较   /   单机 2,048 个世界',22,weight=700)
    text(48,236,'训练环境 × 算子',16,muted)
    text(510,236,'平均盈余 R',16,muted,'end')
    text(590,236,'存活',16,muted,'end')
    for i,r in enumerate(rate[:4]):
        y=275+i*41;col=teal if i==3 else muted
        text(48,y,r['arm'].replace('_',' × '),19,col)
        line(170,y-6,170+float(r['R'])*.46,y-6,col,14)
        text(510,y,f'{float(r["R"]):.2f}',19,col,'end')
        text(590,y,r['alive'],18,ink,'end')
    line(623,187,623,420)
    text(658,201,'主组盈利生命   /   按初生接线分层',22,weight=700)
    for x,m in [(658,'场景'),(833,'眼肌对齐'),(1024,'其他接线')]:text(x,236,m,16,muted)
    for i,k in enumerate(['E9_C9','pvp']):
        text(658,278+i*50,['单机','四人'][i],20)
        for j,key in enumerate(['aligned','other']):
            a=wiring[k][key];text([833,1024][j],278+i*50,f'{a["profit_count"]} / {a["worlds"]:,}',23,[teal,rust][j],weight=700)
    text(658,373,'错位个体也能收获，但没有积累出正盈余。',18)
    text(658,407,'两个主效应与交互效应均未通过单侧 Holm 校正。',17,muted)
    line(48,440,1212,440)
    for j,(field,head,top) in enumerate([('R','平均繁殖盈余 R',1000),('N768','全寿命平均活细胞数（死后补零）',16)]):
        off=48+594*j;text(off,485,head,21,weight=700)
        for t in [0,top/2,top]:
            y=706-176*t/top;line(off+67,y,off+534,y);text(off+56,y+5,int(t),14,muted,'end')
        for k,col in [('W3',teal),('W4',rust)]:
            series=[r for r in rows if r['mode']==k and r['arm']=='Main']
            pts=[]
            for i,r in enumerate(series):
                x=off+73+90*i;y=706-176*float(r[field])/top
                if not k=='W4':text(x,733,r['cap'],16,muted,'middle')
                pts.append(f'{x},{y:.2f}')
                buf.append(f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="{col}"/>')
            buf.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="3"/>')
    for j,(k,col) in enumerate([('W3',teal),('W4',rust)]):
        x=48+j*100;line(x,776,x+32,776,col,4);text(x+39,782,k,17,col)
    text(263,782,'横轴为容量上限，逐档扩大四倍。每档 256 对。两个生境合计仅 8 / 512 个生命长过 256 胞。',17,muted)
    return '\n'.join(buf+['</svg>',''])
if __name__=='__main__':
    with (OUT/'overview.svg').open('x') as f:f.write(render())
