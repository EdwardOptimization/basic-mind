"""One static, offline figure derived only from the sealed ledgers."""
from pin import OUT
from protocol import CAPS
from xml.etree import ElementTree as xml
import sys,json,csv

def figure():
    data=json.loads((OUT/'summary.json').read_text())
    stages=json.loads((OUT/'graduation.json').read_text())
    with (OUT/'retention.csv').open() as f: records=list(csv.DictReader(f))
    exposures=json.loads((OUT/'exposure.json').read_text())
    ink='#162d3b';muted='#516674';teal='#006d6c';red='#a33922';rule='#d7e2e0';paper='#f6f8f5'
    a=['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="862" viewBox="0 0 1320 862" role="img">',
       '<title>8B-12 后半生变化与容量对照</title>',
       '<desc>存活者开壳与破酸前后对照，各场 256 个世界的容量梯度。</desc>',
       f'<rect width="1320" height="862" fill="{paper}"/>',
       '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
    def label(x,y,t,size=15,color=ink,anchor='start',weight=400):
        a.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{t}</text>')
    def box(x,y,w,h,c,r=0):
        a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
    def line(x,y,w):
        box(x,y,w,1,rule)
    def series(points,color):
        a.append('<polyline fill="none" stroke-width="3" stroke="'+color+'" points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in points)+'"/>')
        for x,y in points:a.append(f'<circle cx="{x}" cy="{y:.2f}" r="3.2" fill="{color}"/>')
    label(40,44,"V5   /   8B-12     ·     NATURAL-B",15,teal,weight=700)
    label(40,90,"方向软饱和下的开壳、避毒与容量扩展",32,weight=700)
    label(1280,82,f"Holm 通过 {stages['holm_hits']} / {stages['family']}",20,teal if stages['science_conjunction'] else red,'end',700)
    box(36,122,599,278,'white',10);box(653,122,631,278,'white',10)
    label(59,158,'主组存活者    ·    前 384 拍 → 后 384 拍',20,weight=700)
    for x,name in zip((68,225,397,563),('场景','开壳','破酸','压壳接触')):
        label(x,198,name,15,muted,'start' if x==68 else 'middle',600)
    for i,(panel,name) in enumerate([('solo','单机'),('pvp','四人')]):
        row=exposures[panel]['survived']
        y=248+55*i
        line(59,y-31,550)
        label(68,y,name+f"  {row['n']} 生",16)
        for x,k in zip((225,397,555),('hard','acid','cracks')):
            z,w=row[k]
            label(x,y,f'{z:,} → {w:,}',15,ink if k=='cracks' else teal if (z>w)==(k=='acid') else red,'middle',600)
    adapt=stages['sectors']['adaptation']['passed']
    fast=sum(sum(exposures[p]['all']['fast']) for p in ('solo','pvp'))
    label(59,374,f'全样本超速破酸共 {fast} 次。前后半生检验通过 {adapt} / 4 项，死亡世界差值记零。',14,muted)
    label(675,158,'容量 32   ·   每档 256 生的存活比例',20,weight=700)
    for i in range(3):
        line(742,194+i*77,505);label(729,200+i*77,str(100-50*i)+'%',13,muted,'end')
    for key,color,text,x in [('sparse',teal,'贫瘠',1080),('high',red,'高礁',1160)]:
        label(x,158,'● '+text,14,color)
        series([(742+505*int(r['tick'])/768,348-154*int(r['alive'])/256) for r in records if r['panel']==key],color)
    for j in range(5):label(742+505*j/4,375,f'{192*j}',14,muted,'middle')
    label(40,447,'同一份 DNA 在不同发育上限下的整生表现',21,weight=700)
    label(1280,447,'各行 256 个配对世界   ·   R 为每出生平均净盈余',15,muted,'end')
    box(36,467,1248,303,'white',10)
    for j,cap in enumerate(CAPS):label(361+160*j,503,f'上限 {cap}',15,muted,'middle')
    for i,(k,text) in enumerate(zip(['sparse','low','medium','high'],['贫瘠','低复杂','中礁','高礁'])):
        y=539+63*i;line(59,y-24,1195);label(60,y+10,text,18,ink,weight=700)
        label(205,y,'平均 R',14,muted);label(205,y+24,'活拍胞数',13,teal)
        for j,cap in enumerate(CAPS):
            s=data[k][str(cap)];x=361+160*j
            label(x,y,f"{s['R']:,.1f}",17,ink,'middle',600)
            label(x,y+24,f"{s['mean_cells']:.2f}",14,teal,'middle')
    label(40,808,f"每场 512 生。主组单机 R 为 {data['solo']['Natural-B']['R']:,.1f}，四人场为 {data['pvp']['Natural-B']['R']:,.1f}。单锥扫描与三锥覆盖见分项账本。",17,ink,weight=600)
    label(40,838,'活拍胞数按全部存活拍加权，不能代替存活率。跨环境规模检验先按每生求活拍均值，再配对计算。',15,muted)
    a.append('</g></svg>')
    b=('\n'.join(a)+'\n').encode();xml.fromstring(b)
    return b

def check(save=False):
    b=figure();p=OUT/'overview.svg'
    if save:p.write_bytes(b)
    assert p.read_bytes()==b
if __name__=='__main__':check('--write' in sys.argv)
