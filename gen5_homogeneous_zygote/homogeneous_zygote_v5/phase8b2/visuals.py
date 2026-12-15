"""Standalone SVG and offline evidence explorer. Values are recomputed from frozen files."""
from protocol import *
import csv,base64,zlib
from html import escape
def observed():
    books=json.loads((OUT/'summary.json').read_text())
    rows=list(csv.DictReader((OUT/'selection.csv').read_text().splitlines()))
    evo=[]
    for i in range(192):
        v=[r for r in rows if int(r['generation'])==i and r['arm']=='B']
        evo.append([np.mean([float(r[k]) for r in v]) for k in ['cells','cells_parent','births','R','R_top']])
    return books,np.array(evo)
def layout(d,e):
    white='#fffef9';ink='#123834';muted='#526a68';teal='#008675';orange='#b85427';grey='#d7ded7'
    q=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1300 930" width="1300" height="930" role="img" aria-label="Phase 8B-2 双场、发育与容量结果">',
       '<rect width="1300" height="930" fill="#f1f2eb"/>',
       '<style>text{font-family:Inter,Arial,"Noto Sans CJK SC","Noto Serif CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
    def title(x,y,text,size=16,color=ink,bold=False,align='start'):
        q.append(f'<text x="{x}" y="{y}" font-weight="{700 if bold else 400}" font-size="{size}" text-anchor="{align}" fill="{color}">{escape(text)}</text>')
    def rect(x,y,w,h,col=white,r=0):
        q.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{col}"/>')
    def line(x,y,x1,y1,col=grey,width=1):
        q.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{col}" stroke-width="{width}"/>')
    def plot(points,col):
        q.append('<polyline fill="none" stroke="'+col+'" stroke-width="2.6" stroke-linejoin="round" points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in points)+'"/>')
    title(40,40,'NATIVE LIFE    /    V5   +   PHASE 8B-2                                         NATURAL-B    •    80 B DNA    /    8 ISLANDS',16,teal,True)
    title(40,98,'冠军依靠实时感官觅食，发育仍停在单胞',40,ink,True)
    title(41,133,'冻结后从一颗细胞重长。单机与四人场共 1,024 个独立世界，冠军分裂 0 次。',19,muted)
    for a,(key,label) in enumerate([('solo','单机'),('pvp','四人场')]):
        left=36+a*626
        rect(left,164,603,321,r=14)
        title(left+21,204,label+'   /   终生净繁殖盈余 R',23,ink,True)
        title(left+578,203,'512 世界均值',15,muted,False,'end')
        for i,(arm,tag) in enumerate([('Natural-B','自由发育'),('Unicell-Evo','独立单胞选育'),('Unicellular-Clamp','同基因禁分裂'),('Plasticity-Off','停可塑'),('Sensory-Zero','中途归零'),('Sensory-Permuted-Live','中途乱线')]):
            val=d[key][arm]['R']; y=242+i*39
            title(left+21,y,tag,17)
            rect(left+174,y-15,311,17,'#edf0ec',3)
            rect(left+174,y-15,val*311/100000,17,[teal,orange,teal,muted,muted,muted][i],3)
            title(left+577,y,f'{val:,.0f}',17,ink,True,'end')
    for a in range(2):rect(36+a*626,504,603,340,r=14)
    title(57,545,'演化中胞数迅速下降',23,ink,True)
    title(57,577,'每生末态，8 岛平均',16,muted)
    title(400,576,'全群',16,teal,True)
    title(466,576,'繁衍候选',16,orange,True)
    for t in (1,1.5,2):
        y=786-129*(t-1)
        line(110,y,606,y)
        title(98,y+6,f'{t:.1f}',16,muted,False,'end')
    for j,color in enumerate([teal,orange]):
        plot([(110+i*496/191,786-(v-1)*129) for i,v in enumerate(e[:,j])],color)
    for i in [0,48,96,144,191]:title(110+496*i/191,819,f'{i} 代',15,muted,False,'middle')
    title(686,545,'放宽容量，所有世界的 R 均未变',23,ink,True)
    title(686,577,'每档 256 个配对世界 · 单机',16,muted)
    for t in [0,50000,100000]:
        y=786-t*.0017
        line(742,y,1218,y)
        title(728,y+6,('0' if t==0 else f'{t//1000}k'),16,muted,False,'end')
    for level,tag,col in [('low','低',muted),('medium','中',teal),('high','高',orange)]:
        pts=[(749+i*90,786-d[level][str(c)]['R']*.0017) for i,c in enumerate(CAPS)]
        plot(pts,col)
        for x,y in pts:q.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{col}"/>')
        title(1130,pts[-1][1]+6,tag+f"  {d[level]['32']['R']:,.0f}",16,col,True)
    for i,c in enumerate(CAPS):title(749+i*90,819,f'{c}',15,muted,False,'middle')
    title(1240,819,'容量上限',15,muted,False,'end')
    title(40,880,'13 / 29 项通过 Holm 校正     ·     感官归零与乱线在第 192 拍后分叉     ·     未观察到胞间分化或正向规模效应',18,ink,True)
    title(40,911,'独立扩展复核发现低概率盲推获利。灰度和乱色对照限制了将在线可塑收益归因于学习光谱含义的解释。',16,muted)
    return ''.join(q)+'</svg>'
def compose():
    d,e=observed()
    svg=layout(d,e)
    order=sorted(json.loads((OUT/'primary.json').read_text())['picks'].items(),key=lambda z:z[1])
    values=dict(names=[n for n,_ in order],tests=json.loads((OUT/'tests.json').read_text()),
        trend=e.round(4).tolist(),hero=svg,challenge=json.loads((OUT/'counterexamples.json').read_text()),
        details={k:{arm:{a:b for a,b in r.items() if not isinstance(b,list) or a in ('timeline','mass_by_rate')} for arm,r in v.items()} for k,v in d.items()})
    stream=base64.b64encode(zlib.compress((OUT/'frames.bin').read_bytes(),9)).decode()
    html=(SRC/'dashboard.html').read_text().replace('__JSON__',json.dumps(values,ensure_ascii=False,separators=(',',':'))).replace('__TAPE__',stream)
    return {'overview.svg':svg,'MICROSCOPE.html':html}
def run_viz(save=False):
    for name,s in compose().items():
        if save:(OUT/name).write_text(s)
        assert (OUT/name).read_text()==s
if __name__=='__main__':run_viz('--write' in sys.argv)
