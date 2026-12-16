"""Rebuild the static summary directly from the sealed statistics."""
import csv,json
from html import escape
from pin import OUT
def render():
    def rows(f):return list(csv.DictReader((OUT/'score'/f).read_text().splitlines()))
    d={(r['panel'],int(r['cap'])):r for r in rows('all_cells.csv')}
    grad=json.loads((OUT/'score/graduation.json').read_text())
    reps={(r['load'],r['cap']):r for r in rows('replication.csv')}
    ink='#182e40';mute='#526979';cool='#00796e';warm='#b44832';blue='#3259a3';rule='#dce6e9'
    a=['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1190" viewBox="0 0 1440 1190" role="img" aria-labelledby="title desc">',
       '<title id="title">Phase 11A 世界负荷与脑规模的二维配对评测</title>',
       '<desc id="desc">回投电流更活跃，主冠军各高负荷面板的大容量净盈余均低于十六胞。统计和工程验收分别列出。</desc>',
       '<style>text{font-family:DejaVu Sans,Noto Serif CJK SC,Microsoft YaHei,sans-serif;font-variant-numeric:tabular-nums}</style>']
    def rect(x,y,w,h,c,r=0):a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def line(x,y,x2,y2,c=rule,width=1,dash='none'):a.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def txt(x,y,s,n=17,c=ink,wt=400,align='start'):a.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{n}" fill="{c}" font-weight="{wt}">{escape(str(s))}</text>')
    def R(k,c):return float(d[k,c]['R'])
    rect(0,0,1440,1190,'#f3f6f6')
    rect(0,0,1440,159,ink);rect(49,32,7,95,'#64d3c0')
    txt(78,49,'BASIC MIND    /    V5     •     PHASE 11A     /     2D',16,'#a8e5dd',700)
    txt(76,96,'回投电流恢复，高负荷下的扩容收益仍未出现',35,'white',700)
    txt(78,130,'80 B 冻结 DNA     ·     8 个感受束     ·     16 胞选育上限     ·     128 个配对世界 / 主格',18,'#dbe7ea')
    txt(1384,57,'必经检验',16,'#d1e5e6',500,'end')
    txt(1384,100,f"{grad['required_pass']} / {grad['required']}",40,'#ffa889',700,'end')
    txt(1384,130,f"Holm   {grad['holm_pass']} / {grad['family']}",17,'white',500,'end')
    for x,w in [(48,794),(864,528)]:rect(x,181,w,451,'white',16)
    txt(74,222,'01   允许容量与平均终身盈余',24,ink,700)
    txt(74,252,'纵轴为千卡，横轴为容量上限，虚线标记训练上限。',16,mute)
    cols={'L1':cool,'L2':'#8273ad','L3':blue,'L4':warm,'L4X':'#bc7700','L0':'#81929b'}
    xx=[145,234,323,412,527,642,757];caps=[1,4,8,16,64,256,1024]
    for q in range(5):
        y=543-q*56;line(137,y,772,y);txt(119,y+6,q*100,15,mute,400,'end')
    line(412,282,412,543,'#859ba5',1.7,'5 5')
    for c,x in zip(caps,xx):txt(x,570,f'{c:,}',15,ink,700 if c==16 else 400,'middle')
    for j,(k,col) in enumerate(cols.items()):
        pts=[(x,543-R(k,c)*.00056) for x,c in zip(xx,caps)]
        a.append('<polyline points="'+' '.join(f'{x},{y:.2f}' for x,y in pts)+f'" stroke="{col}" fill="none" stroke-width="3"/>')
        for x,y in pts:a.append(f'<circle cx="{x}" cy="{y:.2f}" r="4.6" fill="{col}" stroke="white" stroke-width="1.2"/>')
        x=105+118*j;line(x,600,x+25,600,col,4);txt(x+34,606,k,16,col,700)
    txt(889,222,'02   扩容较 16 胞的净变化',24,ink,700)
    txt(889,252,'每格上行为千卡，下行为独立谱系正差数。',16,mute)
    for j,c in enumerate(caps[4:]):txt(1016+134*j,296,f'{c:,} 胞',17,ink,600,'middle')
    for i,k in enumerate(['L3','L4','L4X']):
        y=310+83*i;txt(888,y+46,k,18,cols[k],700)
        for j,c in enumerate(caps[4:]):
            q=(R(k,c)-R(k,16))/1000
            x=1016+134*j;rect(x-62,y,124,76,'#f6d4c5' if q<-60 else '#fbe7dc' if q<-20 else '#f8f2ec',6)
            txt(x,y+33,f'{q:+.1f}',22,warm,700,'middle')
            txt(x,y+59,reps[k,str(c)]['k_positive']+' / 8',16,ink,400,'middle')
    txt(889,585,'每岛每格另测 32 个世界。九项对比均无谱系',16,mute)
    txt(889,609,'通过全族校正。L4X 为未见内圈涌泉拓扑。',16,mute)
    for x,w in [(48,663),(733,659)]:rect(x,654,w,379,'white',16)
    txt(75,695,'03   同一 DNA 换核，1,024 胞',24,ink,700)
    txt(75,725,'回投率按抽样边拍汇总。删边使至少一轴的量化电流改变。',16,mute)
    for x,name in [(75,'测试场'),(221,'内核'),(350,'有效回投'),(662,'平均盈余')]:txt(x,768,name,16,mute,600,'end' if x==662 else 'start')
    xx=[r for r in rows('orthogonal.csv') if r['dna_origin']=='Load']
    for i,r in enumerate([xx[1],xx[0],xx[3],xx[2]]):
        y=807+i*48;line(75,y-27,676,y-27)
        f=float(r['return_activity']);c=cool if r['kernel']=='C11' else mute
        txt(75,y,'10B clean' if i<2 else 'L4',17);txt(221,y,r['kernel'],17,c,700)
        rect(350,y-14,122,12,'#e1eaeb',4);rect(350,y-14,122*f,12,c,4)
        txt(550,y,f'{f:.1%}',17,c,600,'end');txt(662,y,f"{float(r['R']):,.0f}",19,ink,600,'end')
    txt(75,1004,'新核回投改善 2/2，净盈余正向检验 0/2。',17,warm,600)
    txt(760,695,'04   大容量机制切除，L4 · 1,024 胞',24,ink,700)
    txt(760,725,'完整体减对照的平均盈余，单位为千卡。正值表示完整体领先。',16,mute)
    line(1130,752,1130,970,ink,1.5)
    for i,(k,label) in enumerate([('Fixed','出生禁塑'),('Isolate','断胞间边'),('Random','随机 DNA'),('Freeze96','96 拍后禁塑'),('Silent','静默内部胞')]):
        y=771+43*i;v=(R('L4',1024)-R(k+'.L4',1024))/1000
        txt(760,y+5,label,17)
        c=cool if v>0 else warm
        rect(1130+min(0,v)*2.25,y-12,abs(v)*2.25,17,c,3)
        txt(1367,y+4,f'{v:+.1f}',17,c,700,'end')
    txt(760,1004,'仅出生禁塑与断胞间边两项通过 Holm 校正。',17,ink,600)
    rect(48,1051,1344,101,'#dfece9',12)
    txt(75,1090,'L0   4.82 胞 · 128 / 128 存活',20,ink,700)
    txt(536,1090,'零奖赏校准   1,023 / 1,024',20,ink,700)
    txt(994,1090,'守恒残差   水与六种溶质均为 0',19,ink,700)
    txt(75,1128,'首次写盘前方向量程校验中断。冻结配置恢复后，两次独立复演逐字节一致。科学合取未通过，三维考场未开封。',17,mute)
    a.append('</svg>')
    return '\n'.join(a)+'\n'
if __name__=='__main__':(OUT/'overview.svg').write_text(render())
