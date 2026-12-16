"""Render the sealed report from CSV and JSON only, with no display server."""
import csv,json
from xml.sax.saxutils import escape
from pin import OUT

def render():
    s=OUT/'score'
    def table(k):return list(csv.DictReader((s/(k+'.csv')).read_text().splitlines()))
    g=json.loads((s/'graduation.json').read_text())
    water=json.loads((OUT/'development/bridge.json').read_text())['openwater']['samples']
    cap=table('capacity')
    data={k:[r for r in cap if r['mode']==k and r['arm']=='Main'] for k in ['W3','W4']}
    ink='#132e40';mid='#445e6e';line='#d9e3e5';green='#00786d';blue='#345bb2';orange='#a84c22'
    v=['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="988" viewBox="0 0 1440 988" role="img" aria-labelledby="title desc">',
       '<title id="title">Phase 9C · 重传入与跨容量外推</title>',
       '<desc id="desc">在独立旋转和反手性躯体上，神经肌肉映射能在没有奖励时建立。固定外周后，两种环境的平均盈余均在训练上限 16 胞处最高。</desc>',
       '<g font-family="DejaVu Sans, Noto Serif CJK SC, Microsoft YaHei, sans-serif">']
    def rect(x,y,w,h,f,r=0):
        v.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}"/>')
    def txt(x,y,z,n=17,c=ink,b=400,a='start'):
        v.append(f'<text x="{x}" y="{y}" font-size="{n}" fill="{c}" font-weight="{b}" text-anchor="{a}">{escape(str(z))}</text>')
    def path(l,c,width=2,dash=''):
        pts=' '.join('%.2f,%.2f'%(x,y) for x,y in l)
        if dash:dash=' stroke-dasharray="'+dash+'"'
        v.append(f'<polyline points="{pts}" stroke="{c}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" fill="none"{dash}/>')
    def dot(x,y,c,r=5):
        v.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" stroke="#fff" stroke-width="1.7" fill="{c}"/>')
    rect(0,0,1440,988,'#f0f4f3')
    rect(0,0,1440,158,ink)
    txt(54,40,'BASIC MIND     /     V5     /     PHASE 9C                                          2D   ·   FIXED PERIPHERY',16,'#87d4c6',700)
    txt(54,92,'身体方向可以学会，扩容后的盈余却在下降',36,'#ffffff',700)
    txt(55,133,'冻结 80 B DNA    ·    16 束感觉外周    ·    单受精卵重长    ·    主臂训练上限 16 胞',19,'#cee3e4')
    txt(1380,59,'二维未毕业    /    三维未开封',23,'#ffccaa',700,'end')
    txt(1380,99,'必经  %d / %d'%(g['required_pass'],g['required']),23,'white',700,'end')
    txt(1380,133,'单侧 Holm    %d / %d'%(g['holm_pass'],g['family']),17,'#cee3e4',400,'end')
    for L in (36,730):
        rect(L,180,674,368,'white',11);rect(L,567,674,358,'white',11)
    colors=[green,blue]
    for i,(name,key,top,marks) in enumerate([('净繁殖盈余 R','R',22000,[0,5000,10000,15000,20000]),('全生命周期平均实存胞数','N768',500,[0,100,200,300,400,500])]):
        L=36+694*i;X=L+100;W=485;Y=467;H=202
        txt(L+28,219,'0%d    %s'%(i+1,name),21,ink,700)
        for k,w in enumerate(['W3','W4']):
            x=L+486+79*k;dot(x,212,colors[k],6);txt(x+13,218,w,16,colors[k],700)
        rect(X+W*.4,252,W*.6,215,'#f1f5fa')
        for t in marks:
            py=Y-H*t/top
            path([(X,py),(X+W,py)],line,1)
            txt(X-13,py+5,f'{t:,}',14,mid,400,'end')
        path([(X+W*.4,250),(X+W*.4,Y)],'#8a97ab',1.5,'4 6')
        for k,r in enumerate(data['W3']):
            txt(X+W*k/5,Y+25,r['cap'],15,ink if k==2 else mid,700 if k==2 else 400,'middle')
        for k,w in enumerate(['W3','W4']):
            d=[float(r[key]) for r in data[w]]
            points=[(X+W*j/5,Y-H*q/top) for j,q in enumerate(d)]
            path(points,colors[k],3.3,'7 5' if k else '')
            for x,y in points:dot(x,y,colors[k])
            for j in ([2,5] if i==0 else [5]):
                x,y=points[j]
                txt(x+(12 if j==5 else 0),y+(6 if j==5 else -12),format(d[j],',.0f'),16,colors[k],700,'start' if j==5 else 'middle')
        txt(L+28,528,['每档 128 个配对世界。虚线右侧为超训练容量。','按 768 拍计算，死亡后记零。最高容量达到实存 1,024 胞。'][i],16,mid)
    txt(64,607,'03    无热量教学时的方向对齐',21,ink,700)
    txt(64,637,'独立开阔水体台架，1,024 个身体，每点汇总 16 拍',16,mid)
    X,Y,W,H=109,838,458,161
    for i in (0,.5,1):
        y=Y-H*i
        path([(X,y),(X+W,y)],line,1);txt(X-12,y+6,str(i),15,mid,400,'end')
    for i in range(6):txt(X+W*i/5,Y+25,str(16*(1+i)),15,mid,400,'middle')
    for name,lab,color,yoff in [('intact','完整',green,5),('isolate','断内边',blue,-4),('no_assoc','禁二因子',orange,12)]:
        q=water[name]['all']['alignment'];l=[(X+W*i/5,Y-H*d) for i,d in enumerate(q)]
        path(l,color,3)
        for x,y in l:dot(x,y,color)
        txt(X+W+14,l[-1][1]+yoff,lab,16,color,700)
    txt(64,900,'第 60 拍，完整体 %s / 1,024 个方向对齐分数为正。'%format(water['intact']['all']['positive60'],','),16,mid)
    txt(758,607,'04    必经项通过数',21,ink,700)
    txt(758,637,'10 个板块必须同时通过。深礁逐级增益为 0 / 18。',16,mid)
    labels=[('senses','感官与追踪'),('spectrum','光谱学习'),('tissue','组织切除'),('factorial','正交效应'),('controls','大容量对照'),
          ('embodiment','身体校准'),('adaptation','生内适应'),('gentle_harvest','温和取芯'),('delay','传导延迟'),('extrapolation','容量外推')]
    for i,(key,lab) in enumerate(labels):
        x=758+i//5*326;y=683+i%5*49;r=g['blocks'][key];c=green if r['all'] else orange
        txt(x,y,lab,17,ink);txt(x+278,y,'%d / %d'%(r['passed'],r['total']),17,c,700,'end')
        rect(x,y+9,278,5,'#e8edef',2);rect(x,y+9,278*r['passed']/r['total'],5,c,2)
    txt(42,963,'预登记单次盲测    ·    调整后 p < 0.05    ·    两次独立 16 线程复演，逐字节零差异',16,mid)
    txt(1398,963,'9C     /     01',16,mid,700,'end')
    return '\n'.join(v+['</g>','</svg>',''])
if __name__=='__main__':
    (OUT/'overview.svg').write_text(render())
