"""Generate a self-contained print graphic from the immutable primary ledger."""
import json,csv
from html import escape
from pin import OUT
def draw(score,path):
    def rows(name):return list(csv.DictReader((score/(name+'.csv')).open()))
    results=rows('outcomes')
    table={(r['domain'],r['arm']):r for r in results}
    dist=json.loads((score/'diagnosis.json').read_text())
    bd=json.loads((score/'boundaries.json').read_text())
    verdict=json.loads((score/'graduation.json').read_text())
    assert not verdict['criterion_7_2'] and not verdict['halving_domains']
    b='#102e3b';muted='#46616b';green='#007d73';red='#b54233';gold='#ad6c14';white='#ffffff'
    v=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1380 960" width="1380" height="960" role="img" aria-labelledby="ti desc">',
       '<title id="ti">Phase 8D 冻结 DNA 跨域检验</title>',
       '<desc id="desc">每域 256 个出生。B256 三轮可靠性与容量曲线，破损耗竭与撤令诊断。</desc>',
       '<style>text{font-family:"Noto Sans CJK SC","Noto Serif CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
    def box(x,y,w,h,col,rad=0):v.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{col}"/>')
    def text(x,y,label,size=18,col=b,weight=400,align='start'):
        v.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{col}">{escape(str(label))}</text>')
    def line(x1,y1,x2,y2,clr,w=1):
        v.append(f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="{clr}" stroke-width="{w}"/>')
    box(0,0,1380,960,'#f1f5f3');box(0,0,1380,146,b)
    text(44,40,'V5     /     PHASE 8D      •      80 B   FROZEN DNA       /       768 WORLDS',16,'#9bd9cf',600)
    text(42,96,'多细胞发育跨过了躯体边界，可靠控制仍未迁移',36,white,700)
    text(1332,70,'0 / 3',46,white,700,'end');text(1332,106,'§7.2 样本减半',18,'#9bd9cf',500,'end')
    for i,(dom,title,mechanism) in enumerate([('H1','三维旋转臂','解栓后继续驱动'),('H2','间接推块','在途指令与惯性'),('H3','延迟 MIMO','耗竭与突然换线')]):
        left=38+i*442;w=418;start=left+22
        d=table[dom,'B256']
        box(left,164,w,574,white,15)
        text(start,205,dom+'    '+title,23,b,700)
        text(start,244,'最佳连续三轮中最低的成功数',17,muted)
        text(start,295,d['best3']+' / 256',34,b,700);text(left+w-22,295,'门槛 154',18,red,600,'end')
        box(start,312,374,9,'#e3ece9',4)
        box(start,312,374*int(d['best3'])/256,9,green,3)
        marker=start+374*154/256;line(marker,305,marker,328,red,3)
        text(start,366,'无损成功回合总数',19,b,700)
        text(left+w-20,366,'B  /  8,448 回合',15,muted,400,'end')
        data=[int(table[dom,'B'+c]['safe_rounds']) for c in ['1','4','16','64','256']]
        for a in [0,125,250]:
            y=528-a*.52
            line(start+37,y,start+366,y,'#dce6e4');text(start+28,y+5,a,13,muted,400,'end')
        pts=[]
        for t,(c,k) in enumerate(zip([1,4,16,64,256],data)):
            x=start+57+t*73;y=528-k*.52
            if pts:line(*pts[-1],x,y,green,3)
            pts.append((x,y))
        for (x,y),c,k in zip(pts,[1,4,16,64,256],data):
            v.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{green}"/>')
            text(x,y-12,k,17,green,700,'middle');text(x,553,c,15,muted,500,'middle')
        text(start+197,580,'细胞容量上限',15,muted,500,'middle')
        text(start,620,'B256   单命结局',19,b,700)
        x=start
        for j,(k,name,col) in enumerate([('broke','破损',red),('starved','耗竭',gold),('survive','存活',green)]):
            length=374*int(d[k])/256;box(x,642,length,18,col);x+=length
            text(start+j*132,699,name+' '+d[k],17,col,600)
        box(left,756,w,142,'#e0ebe7',12)
        text(start,790,mechanism,19,b,700)
        if i<2:
            r=dist[dom]['mechanics']
            text(start,826,f"下一拍撤令可避免 {r['breaks_avoided']} / {r['factual_breaks']} 次过线后破损",16,b)
            text(start,861,f"实际过线后有 {bd[dom]['already_queued']} 次破损早于撤令生效",16,muted)
        else:
            text(start,826,f"只有 {bd[dom]['reached_switch']} 个生命进入第 17 轮",16,b)
            text(start,861,f"至第 {bd[dom]['latest_round']} 轮末，已无存活个体",16,muted)
    text(44,937,'原版 8B 同世界配对   •   每域 256 生 × 33 轮   •   死后不重启   •   撤令是独立物理旁听，未反馈给控制器',16,muted)
    path.write_text('\n'.join(v+['</svg>','']))
if __name__=='__main__':draw(OUT/'score',OUT/'overview.svg')
