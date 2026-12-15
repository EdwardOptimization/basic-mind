"""Small deterministic plot from paired risk and real force receipts, no chart library."""
from html import escape
import numpy as np
from ..collect import FULL, RESULTS
from ..audit_results import PANELS, PRIOR
from .summarize import indices


def draw(run,data):
    choices=data["planner_pairs.csv"]
    task=run[PANELS[2]]
    drawer=[(i,x) for i,x in enumerate(choices) if x["body"]=="drawer_c"]
    pivot,maximal=max(drawer,key=lambda pair:pair[1]["peak_N"])
    frame=next(row for row in data["contact_pairs.csv"]
               if row["world"]==maximal["world"] and row["arm"]=="Full" and row["area"]=="C2")
    assert frame["event_t"]>=0 and len(drawer)==20
    full_index=list(indices(task[FULL]["records"]))[pivot][1]
    prior_index=list(indices(task[PRIOR]["records"]))[pivot][1]
    with np.load(RESULTS/"witness_substeps.npz",allow_pickle=False) as tape:
        series=[tape[name][k,...,0] for name,k in ((FULL+"/c",full_index),
                (PRIOR+"/c",prior_index),("no_prebrake_c_attempt2",pivot))]
    assert series[0].max()==maximal["peak_N"] and series[1].max()==maximal["prior_peak_N"]
    ink, gray, red, green, orange, navy, grid="#172f46","#4b6176","#b8322e","#08796d","#ae6607","#3b61ad","#d8e1e8"
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 488" width="1120" height="488" role="img">',
           '<title>抽屉二试的预测与实测</title>',
           '<desc>左边按同一世界的先验计算预测风险差。右边只展示主臂所受峰值最大的一个世界。</desc>',
           '<rect width="1120" height="488" fill="#fcfdff"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,Noto Serif CJK SC,sans-serif">']
    def text(x,y,t,color=ink,size=14,align="start",bold=400):
        lines.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{align}">{escape(str(t))}</text>')
    def line(x1,y1,x2,y2,color=grid,width=1,dash=""):
        style=f' stroke-dasharray="{dash}"' if dash else ''
        lines.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"{style}/>')
    def dot(x,y,r,color):
        lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="#fff" stroke-width="1.5"/>')
    text(30,37,"抽屉二试   /   预测风险下降时，实物仍可能过载",size=22,bold=700)
    text(30,66,"20 个同布局配对 · 每点一个世界",gray,15)
    text(580,66,"峰值最大的一例 · "+maximal["world"],gray,14)
    def y(force):
        return 374 - force*1.34
    for start,end in ((74,518),(616,1084)):
        text(start,100,"机器人接触力  /  N",gray,13)
        for n in (0,40,85,120,160,200):
            c=red if n==85 else gray
            line(start,y(n),end,y(n),red if n==85 else grid,1.25 if n==85 else 1,"5 4" if n==85 else "")
            text(start-9,y(n)+5, n,c,13,"end")
    lo=min(x["full"]-x["prior_full"] for _,x in drawer)
    xlo=int(np.floor(lo*20))*5
    xhi=5
    def x(r):
        return 74+444*(100*r-xlo)/(xhi-xlo)
    line(x(0),y(0),x(0),y(200),gray,1.25,"4 3")
    for tick in range(xlo,xhi+1,5):
        text(x(tick/100),396,f"{tick/100:+.2f}" if tick else "0",gray,13,"middle")
    for i,record in drawer:
        delta=record["full"]-record["prior_full"]
        assert xlo <= 100*delta <= xhi
        dot(x(delta),y(record["peak_N"]),6 if record["broke"] else 5,red if record["broke"] else green)
    text(296,425,"预测全程风险上界差  /  所选减先验",align="middle")
    text(30,465,"红点为真实越线，竖线左侧表示预测更安全。",red,14)
    left=max(0,min(frame["event_t"]-4,111))
    right=left+8
    def t(step):
        return 616 + 468*(step-left)/(right-left)
    for index in (2,1,0):
        color=(red,green,navy)[index]
        points=[]
        values=series[index].reshape(-1)
        for j in range(3*left,3*right+1):
            points.append(f"{t(j/3):.2f},{y(values[j]):.2f}")
        lines.append('<polyline points="'+' '.join(points)+f'" fill="none" stroke="{color}" stroke-linejoin="round" stroke-width="2.3"/>')
    for step in range(left,right+1):
        text(t(step),396,step,gray,13,"middle")
    loc=int(series[0].argmax())
    dot(t(loc/3), y(maximal["peak_N"]), 5, red)
    text(t(loc/3), y(maximal["peak_N"])-12,f"{maximal['peak_N']:.1f} N",red,14,"middle",600)
    text(850,425,"控制拍  /  每拍 3 个物理子步",align="middle")
    for j,(name,color) in enumerate(zip(("Full","PriorOnly","关闭预阻尼"),(red,green,navy))):
        line(613+160*j,460,642+160*j,460,color,3)
        text(650+160*j,465,name,color,14)
    lines.append("</g></svg>")
    return "\n".join(lines)+"\n"
