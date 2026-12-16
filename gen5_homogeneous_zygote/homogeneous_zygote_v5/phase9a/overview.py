"""A deterministic, offline figure drawn solely from the scored CSV and JSON tables."""
from pathlib import Path
import json,csv,math
from html import escape
from xml.etree import ElementTree as ET
from pin import OUT

BG='#f5f2e9';WHITE='#fffefa';NAVY='#112f38';TEAL='#057767';OCHRE='#ba590c'
BLUE='#3759a3';GRAY='#5b6e70';LIGHT='#dce5e1';RED='#ba4435'
def figure(root):
    def load(n):return json.loads((root/(n+'.json')).read_text())
    def tab(n):
        with (root/(n+'.csv')).open() as f:return list(csv.DictReader(f))
    cap={(r['world'],int(r['cap'])):r for r in tab('capacity') if r['arm']=='B'}
    grade=load('graduation')
    solo=load('adaptation')
    eff={r['name']:r for r in load('tests')}
    s=[];a=s.append
    a('<svg xmlns="http://www.w3.org/2000/svg" width="1460" height="1120" viewBox="0 0 1460 1120" role="img" aria-labelledby="title desc">')
    a('<title id="title">Phase 9A 源生态留出复验</title><desc id="desc">容量和发育、后半生卸力、配对消融、变线校准的冻结结果。数表见 score。</desc>')
    a('<style>text{font-family:"DejaVu Sans","Noto Sans CJK SC","Noto Serif CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>')
    def rect(x,y,w,h,c,r=0):
        a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
    def t(x,y,text,size=18,c=NAVY,b=400,anchor='start'):
        a(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{b}" text-anchor="{anchor}">{escape(str(text))}</text>')
    def line(x,y,x1,y1,c=LIGHT,w=1):
        a(f'<line x1="{x}" x2="{x1}" y1="{y}" y2="{y1}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
    def dot(x,y,r,c):
        a(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
    def label(x,y,n,title,detail):
        t(x,y,n,17,TEAL,700);t(x+45,y,title,24,NAVY,700);t(x,y+30,detail,16,GRAY)
    def pct(r):
        return '—' if r is None else f'{100*r:.1f}%'
    rect(0,0,1460,1120,BG);rect(0,0,1460,152,NAVY)
    t(46,41,'V5    /    09 A     +     SOURCE ECOLOGY     /     96 B     /     NATURAL-B',16,'#87dac8',700)
    t(45,96,'跨尺度发育、在途制动与接线恢复',37,WHITE,700)
    t(46,130,'冻结 DNA    ·    每生从一胞重长    ·    两轴根独立换向    ·    只测源生态',18,'#c7dbd6')
    state='成立' if grade['science_conjunction'] else '未成立'
    t(1410,52,'毕业合取'+state,29,'#a7efc9' if grade['science_conjunction'] else '#ffc794',700,'end')
    t(1410,91,f"必经 {grade['required_hits']} / {grade['required']}     电气 {grade['switch_joint']} / 6",22,WHITE,700,'end')
    t(1410,127,f"单侧 Holm 0.05    全族 {grade['holm_hits']} / {grade['family']}",18,'#c7dbd6',400,'end')
    rect(34,176,852,395,WHITE,16);rect(906,176,520,395,WHITE,16)
    label(64,219,'01','放宽容量后，一生能留下多少热量','每格 128 个配对世界，纵轴单位为百万热量，横轴按 log₂ 间隔')
    worlds=[('W4',TEAL),('W3',OCHRE),('W2',BLUE)]
    for i,(w,c) in enumerate(worlds):
        x=484+112*i
        line(x,277,x+24,277,c,4);t(x+32,283,w,17,c,700)
    xs=[1,4,16,64,128,256]
    high=max(.25,math.ceil(max(float(cap[w,k]['mean_R']) for k in xs for w,c in worlds)/250000.)/4)
    def xp(k):return 137+math.log2(k)*76
    def yp(v):return 508-v/(high*1000000)*210
    for i in range(5):
        q=high*i/4;yy=yp(q*1e6)
        line(130,yy,754,yy);t(116,yy+6,f'{q:.2f}',16,GRAY,400,'end')
    for k in xs:t(xp(k),541,k,17,NAVY,600,'middle')
    yt=0
    for w,c in sorted(worlds,key=lambda z:-float(cap[z[0],256]['mean_R'])):
        vals=[float(cap[w,k]['mean_R']) for k in xs]
        points=[(xp(k),yp(v)) for k,v in zip(xs,vals)]
        for (x,y),(u,v) in zip(points,points[1:]):line(x,y,u,v,c,3)
        for x,y in points:dot(x,y,5,c)
        y1=max(yt+24,points[-1][1]);yt=y1
        line(points[-1][0]+6,points[-1][1],772,y1,c)
        t(781,y1+6,f'{vals[-1]/1e6:.3f}',17,c,700)
    label(937,219,'02','实际组织规模','容量 256，按全 768 拍均值计算，死后计零')
    m=grade['morphology']['B']
    t(945,291,'生境',16,GRAY);t(1010,291,'平均存活细胞数',16,GRAY);t(1378,291,'存活 / 128',16,GRAY,400,'end')
    for j,n in enumerate(m['N768']):
        y=327+42*j
        t(945,y+6,f'W{j}',18,NAVY,700)
        rect(1010,y-9,210,18,LIGHT,4);rect(1010,y-9,210*n/max(1,max(m['N768'])),18,TEAL,4)
        t(1288,y+6,f'{n:.1f}',18,NAVY,600,'end');t(1378,y+6,m['alive'][j],18,NAVY,500,'end')
    t(941,542,f"W4 峰值 {m['peak'][4]} 胞    ·    W0 目标均值低于 8 胞",16,GRAY)
    rect(34,591,686,430,WHITE,16);rect(740,591,686,430,WHITE,16)
    label(64,634,'03','提前卸力与在线学习的配对收益','完整体减对照，单位为百万热量。星号表示通过全族校正')
    t(68,706,'切除或参照',17,GRAY);t(506,706,'单机',17,GRAY,400,'end');t(662,706,'四人',17,GRAY,400,'end')
    for j,(key,txt) in enumerate([('NoForecast','去预制动，保留实时压力'),('ForceOff','去接触反力'),('FullPushRef','满推不卸力探针'),('NoBouton','去压力学习'),('Plasticity-Off','出生禁塑'),('NoSynapse-Clamp','同史切断胞间通信'),('NoSigned','去逐触点有符号可塑性')]):
        y=735+39*j
        line(66,y-17,677,y-17)
        t(68,y+8,txt,17)
        for i,arena in enumerate(('solo','pvp')):
            stat=eff[arena+'/R/'+key]
            t(506+i*156,y+8,f"{stat['effect']/1e6:+.3f}"+(' *' if stat['pass'] else '  '),18,TEAL if stat['pass'] else GRAY,700,'end')
    label(770,634,'04','先后半生与换线恢复','碎裂率分母为成功取食加碎裂。早晚使用同一批存活个体')
    t(775,706,'早 → 晚',17,GRAY)
    for j,name in enumerate(['单机','四人']):t(1130+220*j,706,name,17,GRAY,600,'end')
    for j,(x,title) in enumerate([('hard','取食次数'),('acid','破酸次数'),('crush_rate','碎裂率')]):
        y=737+43*j
        line(774,y-16,1384,y-16);t(775,y+8,title,17)
        for i,ar in enumerate(['solo','pvp']):
            pair=solo[ar]['survivors'][x]
            vals=[pct(k) for k in pair] if j==2 else [str(k) for k in pair]
            t(1130+i*220,y+8,' → '.join(vals),18,TEAL if (pair[1]>pair[0])==(j==0) else OCHRE,600,'end')
    line(774,858,1384,858,NAVY)
    t(775,892,'换线后方向投影',20,NAVY,700);t(775,920,'前 16 拍至第 113–240 拍，固定分母',16,GRAY)
    for i,arena in enumerate(('solo','pvp')):
        r=eff[arena+'/root_recalibration']
        t(775+i*301,976,('单机' if i==0 else '四人')+f"   {r['effect']:+.3f}"+(' *' if r['pass'] else ''),25,TEAL if r['pass'] else GRAY,700)
    t(40,1061,'口径    W3 / W4 的 16 → 64 → 256 级差另用每格 544 个配对世界。切除各用同一前缀的 96 或 224 个世界，适应使用每场 512 个世界。',17,NAVY)
    t(40,1095,'边界    训练与评测均在源生态。电气台架使用独立置换、极性与同史反号影子，不能据此推断外部任务的迁移成绩。',17,GRAY)
    a('</svg>')
    return '\n'.join(s)+'\n'

def verify():
    svg=figure(OUT/'score')
    assert svg==(OUT/'overview.svg').read_text()
    assert ET.fromstring(svg).get('width')=='1460'
    return True
if __name__=='__main__':
    with (OUT/'overview.svg').open('x') as f:f.write(figure(OUT/'score'))
    verify()
