import runtime,sys,json
from pathlib import Path
from PIL import Image, ImageFont,ImageDraw
from statistics import mean
from functools import lru_cache
root=Path(sys.prefix)/'lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf'
data=json.loads(Path('results/gate0_preflight.json').read_text())
ink='#122d42';steel='#496476';cyan='#007f80';blue='#3264ba';amber='#a54b14';grid='#dce5e8'
im=Image.new('RGB',(2400,1570),'#eff4f5');p=ImageDraw.Draw(im)
@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype(str(root/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
def txt(x,y,s,size=28,color=ink,b=False,a='lm'):
    p.text((x,y),str(s),font=font(size,b),fill=color,anchor=a)
def line(coords,color=grid,width=2):p.line(coords,fill=color,width=width)
def dot(x,y,r,c):p.ellipse((x-r,y-r,x+r,y+r),fill=c)
def card(x,y,title,sub):
    p.rounded_rectangle((x,y,x+1120,y+585),22,fill='white')
    txt(x+42,y+53,title,37,ink,True)
    txt(x+42,y+106,sub,26,steel)
txt(65,65,'S2-H0    /    Dexterous hand preflight',55,ink,True)
txt(65,144,'RTX 5080     •     MuJoCo 4.2.0     •     200 Hz physics     •     50 Hz control     •     180 s per life',30,steel)
txt(2330,70,'GATE 0    /    PAUSED',35,amber,True,'rm')
txt(2330,140,'No evolution or blind trials',27,steel,False,'rm')
xs=[205+209*j for j in range(5)]
ws=[1024,2048,4096,8192,16384]
card(60,214,'A    Full controller throughput','Million physics substeps per second   /   8,900 timed ticks')
for v in range(0,17,4):
    yy=718-v*20
    line([175,yy,1120,yy]);txt(150,yy,v,23,steel,False,'rm')
for x,w in zip(xs,ws):txt(x,759,f'{w:,}',24,steel,False,'mm')
for i,c in enumerate([cyan,blue]):
    r=data['optimized'][i::2]
    xy=[(x,718-v['Msteps_s']*20) for x,v in zip(xs,r)]
    line(xy,c,6)
    for (x,y),v in zip(xy,r):
        dot(x,y,9,c)
        txt(x,y+(-25 if not i else 28),f"{v['Msteps_s']:.2f}",23,c,True,'mm')
    dot(675+207*i,362,9,c);txt(698+207*i,362,'Hand'+str(16+4*i),23,c,True)
card(1220,214,'B    Four-arm training budget','Minutes for 60 generations   /   4,096 candidates per arm, both hands')
m=data['budget']['best']['minutes_60']
txt(1270,437,f'{m:.2f} min',61,amber,True)
txt(1270,509,'Fastest measured batch',25,steel)
txt(2290,437,'+%.2f min'%(m-75),48,ink,True,'rm')
txt(2290,509,'Above automatic start limit',25,steel,False,'rm')
X=lambda t:1300+(t-60)*24
for l,r,c in [(60,75,'#d0eeea'),(75,90,'#fae6c6'),(90,100,'#eed8d6')]:
    p.rectangle((X(l),590,X(r),650),fill=c)
line([X(m),566,X(m),668],ink,7)
for t in [60,75,90,100]:txt(X(t),694,t,25,ink,True,'mm')
txt(X(75),744,'Auto-start limit',23,steel,False,'mm')
txt(X(90),744,'Stop above 90',23,steel,False,'mm')
groups=['native16','fusedwarp16','native20','fusedwarp20']
labels=['Hand16    FP64','Hand16    FP32','Hand20    FP64','Hand20    FP32']
for j,(title,sub,factor,top) in enumerate([('C    Linear velocity response','Standard deviation by axis   /   mm per second',1000,36),('D    Angular velocity response','Standard deviation by axis   /   radians per second',1,1.2)]):
    x0=60+j*1160
    card(x0,833,title,sub)
    for i,name in enumerate(groups):
        y=1021+i*94
        txt(x0+40,y,labels[i],24,ink,True)
        for k,c in enumerate([cyan,blue,'#8950a4']):
            v=[s['std'][j*3+k]*factor for s in data['physics'][name]['streams']]
            x=x0+300+260*k
            if not i:txt(x+64,975,'XYZ'[k],23,c,True,'mm')
            line([x,y,x+134,y],grid,12)
            line([x,y,x+mean(v)*134/top,y],c,12)
            for u in v:line([x+u*134/top,y-14,x+u*134/top,y+14],ink,3)
            txt(x+244,y,f'{mean(v):.2f}',25,ink,True,'rm')
    txt(x0+40,1370,'Bars show two-stream means. Vertical marks show individual streams.',24,steel)
txt(66,1493,'All physical probes retained the object for 100% of substeps. Each six-axis covariance had rank 6.',30,ink,True)
txt(66,1540,'Response to driven fingers measures physical excitation. Target tracking and memory remain untested.',26,steel)
im.save('figures/gate0_preflight.png',dpi=(220,220))
im.resize((1080,707)).save('tmp/view.png')
