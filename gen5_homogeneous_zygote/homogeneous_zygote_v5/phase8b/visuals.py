"""Standalone SVG panels and a dependency-free HTML data explorer."""
import csv, json, math
from pathlib import Path
from html import escape
from pin import OUT
from readout import ARM, DOMS, TIMES
INK="#172f37";SUB="#4c646c"; GRID="#d6e2e2"; PAPER="#f7faf9"
TEAL="#00756a"; CLAY="#b74520"; PLUM="#8159ae"; GOLD="#b98500";BLUE="#3565b5"
TONES=[TEAL,TEAL,BLUE,TEAL,GOLD,PLUM,CLAY]
TITLE=["多关节旋转臂","工具间接推控","延迟隐模态","安逸参照"]
def value(path):
    with path.open() as f:return list(csv.DictReader(f))
def fmt(v):return ("%.3f"%v).rstrip("0").rstrip(".")
def span(v):return f"{v:.2f}".rstrip("0").rstrip(".")
class Svg:
    def __init__(self,h,title):
        self.data=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1380 {h}" width="1380" height="{h}" role="img" aria-label="{title}"><title>{title}</title>',
        '<style>text{font-family:Inter,"Noto Sans CJK SC","Microsoft YaHei",Arial,sans-serif;font-variant-numeric:tabular-nums} .label{letter-spacing:2px}</style>']
        self.rect(0,0,1380,h,PAPER)
        self.rect(0,0,1380,7,TEAL)
    def txt(self,x,y,msg,size=16,c=INK,b=400,a='start',extra=""):
        self.data.append(f'<text x="{x}" y="{y}" text-anchor="{a}" font-size="{size}" font-weight="{b}" fill="{c}" {extra}>{escape(str(msg))}</text>')
    def line(self,x,y,X,Y,color=GRID,width=1,style=""):
        self.data.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{color}" stroke-width="{width}" {style}/>')
    def dot(self,x,y,r,color,title=""):
        self.data.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"><title>{escape(title)}</title></circle>')
    def rect(self,x,y,w,h,col="white",r=0):
        self.data.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}" rx="{r}"/>')
    def series(self,points,color,width=3,dash=""):
        self.data.append('<polyline stroke-linecap="round" stroke-linejoin="round" fill="none" '+
            f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" points="'+' '.join(f"{x:.2f},{y:.2f}" for x,y in points)+'"/>')
    def render(self):
        return "\n".join(self.data+["</svg>"])+"\n"


def growth(rows):
    chart=Svg(920,"Phase 8B 童年无损学习与破损曲线")
    chart.txt(45,48,"PHASE 8B    /    01     LIFE HISTORY",15,TEAL,700,extra='class="label"')
    chart.txt(45,98,"童年表现与不可逆破损",36,INK,700)
    chart.txt(45,133,"同一生命连续 33 回合，每域 256 个独立出生。已破损或耗竭者保留在分母中，后续成功记零。",18,SUB)
    for x,name,col,dash in [(49,"主组、禁分裂、抹平分化重合",TEAL,""),(401,"独立单胞",BLUE,"7 4"),(600,"冻结突触",GOLD,"2 4"),(790,"随机基因",PLUM,"5 4"),(987,"从零 ES",CLAY,"")]:
        chart.line(x,170,x+42,170,col,3,f'stroke-dasharray="{dash}"');chart.txt(x+54,176,name,16)
    for d in range(3):
        left=30+448*d; x0=left+56;w=350
        chart.rect(left,204,425,608,"#ffffff",15)
        chart.txt(left+24,244,f"H{d+1}     {TITLE[d]}",22,INK,700)
        chart.txt(left+24,273,["16 入 3 出 · 接触解栓","14 入 2 出 · 被动滑块","19 入 4 出 · 第 17 回合重排"][d],15,SUB)
        for ix,(name,key,top,high) in enumerate([("当回合无损成功率","rate",348,[.6,.20,.10][d]),("截至该回合的累计破损率","cumulative_broken",600,1)]):
            chart.txt(left+24,top-34,name,16,SUB,600)
            h=166
            for i in range(5):
                y=top+(4-i)*h/4
                chart.line(x0,y,x0+w,y)
                chart.txt(x0-9,y+5,f"{fmt(100*high*i/4)}%",13,SUB,400,'end')
            def ab(t):return x0+t*w/32
            if d==2:chart.line(ab(16),top,ab(16),top+h,"#aebabc",1.5,'stroke-dasharray="3 4"')
            for t in TIMES:chart.txt(ab(t),top+h+24,fmt(t*100/32)+"%",13,SUB,400,"middle")
            for a in (4,5,2,6,0):
                sub=[r for r in rows if r['domain']==DOMS[d] and r["arm"]==ARM[a]]
                pt=[]
                for i,r in enumerate(sub):
                    frac=float(r[key])/(256 if ix else 1)
                    pt.append((ab(i),top+h*(1-frac/high)))
                assert min(y for x,y in pt)>=top-1e-4
                chart.series(pt,TONES[a],3.5 if a==0 else 2.1,{2:"7 4",4:"2 4",5:"5 4"}.get(a,""))
                if a==0:
                    for t in TIMES:chart.dot(*pt[t],4.5,TEAL,f"第 {t+1} 回合 · "+sub[t]["passed" if ix==0 else key]+"/256")
    chart.txt(45,855,"横轴为当前回合开始前已用的童年回合预算。上排纵轴各自缩放，下排统一为 0–100%。",17,INK,600)
    chart.txt(45,886,"主判据要求连续三回合至少 60% 无损成功。三域均未达到。累计破损不含单独的能量耗竭。",16,SUB)
    return chart.render()


def microscope(stats,forms,diag):
    p=Svg(912,"Phase 8B 发育与门控半衰期分布")
    p.txt(45,48,"PHASE 8B    /    02     MORPHOLOGY",15,TEAL,700,extra='class="label"')
    p.txt(45,95,"选育允许分裂，冠军在终验中始终保持单胞",34,INK,700)
    p.txt(45,132,"终验主组与两项同基因结构切除的全部实流摘要重合。不同世界间的门速变化无法说明同一生命里发生了快慢分工。",17,SUB)
    p.rect(34,162,1312,259,"white",14)
    p.txt(62,201,"选育期间每生末次观测的平均细胞数",19,INK,700)
    p.txt(817,201,"自由生长线全群体",15,TEAL,700);p.txt(1044,201,"按净盈余前四",15,CLAY,700)
    def ax(i):return 109+1190*i/127
    for i,j,b,l in [(0,24,"#eff6ec","浅层"),(24,64,"#ebf4f5","中层为主"),(64,127,"#f5f1fa","深层竞争为主")]:
        p.rect(ax(i),222,ax(j)-ax(i),149,b)
        p.txt((ax(i)+ax(j))/2,246,l,14,SUB,500,"middle")
    for h in range(1,4):
        y=370-(h-1)*71;p.txt(85,y+6,h,14,SUB,400,'end')
        p.line(109,y,1299,y,GRID)
    for group,col in [("all",TEAL),("elite",CLAY)]:
        dat=[x for x in stats if x["line"]==ARM[0] and x["cohort"]==group]
        p.series([(ax(i),370-(float(v['mean_last_cells'])-1)*71) for i,v in enumerate(dat)],col,2.7)
    for i in (0,8,24,48,64,80,96,112,127):p.txt(ax(i),395,i,13,SUB,400,"middle")
    p.rect(34,442,1312,360,"white",14)
    p.txt(61,483,"末次可观测状态 · 每域 256 个出生",20,INK,700)
    p.txt(61,515,"包含破损拍的门速。横线为 5%–95%，粗线为四分位区间，圆点为中位数。",15,SUB)
    for x,label in [(62,"考场"),(207,"均值胞数"),(324,"内连线"),(431,"投射熵"),(542,"细胞门控半衰期分布（拍，对数刻度）"),(1230,"中位数")]:
        p.txt(x,555,label,15,SUB,600)
    def at(q):return 546+645*math.log(q/.125,2)/11
    for k in (.125,.5,2,8,32,128,256):
        x=at(k);p.line(x,571,x,755);p.txt(x,777,span(k) if k>.2 else "0.125",12,SUB,400,"middle")
    for i,(label,key) in enumerate([("安逸","pasture"),("H1 旋转臂","H1"),("H2 推控","H2"),("H3 隐模态","H3"),("H3 随机基因","H3/R")]):
        col=PLUM if i==4 else TEAL
        v=forms[key.split("/")[0]+"/"+(ARM[5] if i==4 else ARM[0])]["last_observed"]
        y=592+i*37
        p.txt(62,y,label,16,col,600)
        for x,item in [(215,"avg_cells"),(332,"avg_internal"),(441,"motor_entropy_nats")]:
            p.txt(x,y,f"{v[item]:.2f}",16,INK)
        p.line(at(v["tau_q05"]),y-6,at(v["tau_q95"]),y-6,col,2)
        p.line(at(v["tau_q25"]),y-6,at(v["tau_q75"]),y-6,col,8)
        p.dot(at(v["tau_q50"]),y-6,6.3,INK)
        p.txt(1230,y,span(v['tau_q50']),15,INK,600)
    p.txt(45,844,"门控半衰期是冻结输入的局部衰减代理，极慢端约为 177.1 拍。H3 有 151/256 个末次观测贴近该边界。",16,SUB)
    p.txt(45,879,"内连线按 16 分量的有向束计，投射熵以 nat 计。紫色为等体制随机出生对照，只作形态参照。",16,SUB)
    return p.render()

SHELL="""<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>8B · 童年交互与同质发育</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7faf9;color:#172f37;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1350px;margin:auto;padding:40px 4%}h1{font-size:clamp(1.8rem,3vw,2.8rem);line-height:1.3}h2{font-size:1.35rem;margin:8px 0 14px}
.small,small{color:#4c646c}header{border-left:5px solid #00756a;padding-left:24px}b{color:#00756a}
article{background:white;padding:24px;margin:28px 0;border:1px solid #d4e0df;border-radius:14px;overflow:auto}
section{display:flex;flex-wrap:wrap;gap:10px;align-items:center}select,button{font-size:1rem;background:#fff;color:#004941;border:1px solid #86aaa7;border-radius:8px;padding:8px 13px;cursor:pointer}
button:hover{background:#ddece8}select{min-width:10em}input{accent-color:#00756a;width: min(400px,85%)}output{font-weight:700;color:#00756a}
table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:8px 12px;border-bottom:1px solid #e3ebeb}th:first-child,td:first-child{text-align:left}
th{font-weight:500;color:#47636a}tr.lead{background:#e6f4f2}caption{text-align:left;font-size:.9rem;padding:18px 0;color:#4c646c}
svg{width:100%;height:auto;display:block;min-width:790px}.scroll{overflow:auto}a{color:#006357}
</style><main>
<header><b>V5　/　PHASE 8B　　同质单受精卵</b>
<h1>能校准固定出力方向，没能持续安全地完成操作</h1>
<p>每个域独立出生 256 次，七行控制器使用相同世界。破损或耗竭后余下回合全部计零。没有一组连续三回合达到 60% 无损成功，无法估计样本减半比。</p></header>
<article><h2>同一生命的童年预算</h2>
<section><label>留出域 <select id="domain"><option value="H1">H1 · 旋转臂</option><option value="H2">H2 · 推控</option><option value="H3">H3 · 隐模态</option></select></label>
<input id="scrub" aria-label="当前回合前已完成回合" type="range" min="0" max="32" step="1" value="4"><output id="when"></output></section>
<section id="budgets"></section>
<table><caption>全体出生按 256 计。幸存条件率只作选择偏差诊断，右列为全部生命截至当回合的真实出力拍。</caption><thead><tr>
<th>评测臂</th><th>通过</th><th>无损成功率</th><th>存活</th><th>条件率</th><th>累计破损</th><th>耗竭</th><th>实拍</th></tr></thead><tbody id="board"></tbody></table>
<p id="story"></p></article>
<div class="scroll">@@GROWTH@@</div>
<article><h2>单命账本 · 过线以后的代价</h2><p>主组在 H1 的 256 个生命里有 233 个完整通过至少一回合，其中 231 个后来破损。在 H2，196 个曾把物体送到目标，只有 73 个曾安全完成一回合。已发生的破损没有从后续分母剔除。</p>
<table><thead><tr><th>留出域</th><th>曾通过</th><th>曾通过且活到最后</th><th>破损总数</th><th>192 拍以后破损</th></tr></thead>
<tbody><tr><td>H1</td><td>233</td><td>2</td><td>254</td><td>222</td></tr><tr><td>H2</td><td>73</td><td>4</td><td>218</td><td>199</td></tr><tr><td>H3</td><td>114</td><td>87</td><td>53</td><td>53</td></tr></tbody></table>
<p class="small">选育寿命上限为 192 拍，留出上限为 2,112 拍。上述时间分布不能单独确认改长选育寿命的效果。</p></article>
<div class="scroll">@@SPECTRUM@@</div>
<article><h2>逐拍旁听 · 分裂与达标后的持续出力</h2>
<p>在主测后读取同一控制器的局部量，所有主账本字节均与原结果一致。触发量必须大于零才有机会分裂。更新门下限为 1/256，触底比例按所有活跃分量计。</p>
<table><thead><tr><th>域</th><th>分裂判定拍</th><th>正触发量</th><th>最大触发量</th><th>门速触底</th><th>平均命令幅度 · 过线前</th><th>过线后</th></tr></thead>
<tbody>@@METER@@</tbody></table>
<p class="small">每个物理回合首次达标当拍归前段。幅度按全部发令分量的绝对值平均，未按姿态、回合时刻或存活状态配平。两阶段的差值仅作诊断。</p></article>
<article><h2>重接线后，能否跟随变化的输入？</h2>
<p>下表为第二次接线的末 64 拍平均有符号对齐度，范围为 −1 到 1。固定目标台架允许个体记住一个出力方向。补充台架要求每对 8 拍输入正负平衡，目标也随输入反向。两项测量没有混入三域成绩。</p>
<table><thead><tr><th>接口</th><th>固定方向</th><th>随输入换向</th><th>同史感官反号差</th></tr></thead><tbody>@@WIRE@@</tbody></table>
<p class="small">固定方向各 3 种形状与 2 段接线均有增益。随输入换向的 6 项补充检验均未通过，不能据此宣称已掌握变动的感官与执行端映射。</p></article>
<article><h2>预登记的配对检验</h2>
<section><label>指标 <select id="hyp"><option value="solved_sum">累计无损成功回合数差</option><option value="breaks_saved">节省的破损生命数</option><option value="late8_minus_early8">末八与首八回合差</option></select></label></section>
<table><caption>按世界成对，正数支持主组。39 项单侧精确符号翻转统一 Holm 校正。区间为未校正的 95% 配对重抽样均值区间。</caption><thead><tr><th>域及对照</th><th>胜 / 负 / 平</th><th>差值合计</th><th>均值区间</th><th>Holm p</th></tr></thead><tbody id="tests"></tbody></table>
</article>
<footer class="small">离线可用 · <a href="score/curves.csv">33 点原表</a>　<a href="score/holm.csv">校正统计</a>　<a href="score/microscope.json">形态测量</a>　<a href="score/sockets.csv">接线台架</a>　<a href="diagnostic/directions.csv">变号对照</a>　<a href="diagnostic/telemetry.json">逐拍旁听</a>　<a href="EVAL_PLAN.md">预登记</a></footer>
</main>
<script>
const curves=@@DATA@@, holm=@@TESTS@@, get=(k)=>document.getElementById(k), pct=(x)=>x===""?"—":(100*Number(x)).toFixed(1)+"%";
function show(){
 const d=get("domain").value,t=Number(get("scrub").value);
 get("when").textContent="第 "+(t+1)+" 回合 · 预算 "+t*100/32+"%";
 get("board").innerHTML=curves.filter(r=>r.domain===d&&Number(r.completed_prior)===t).map((r,i)=>
 '<tr class="'+(i===0?"lead":"")+'">'+[r.arm,r.passed,pct(r.rate),r.surviving,pct(r.conditional),r.cumulative_broken,r.exhausted,Number(r.actual_commands).toLocaleString("en-US")].map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("");
 get("story").textContent=({H1:"H1 第四回合达到主组最高点 118/256。到末回合只剩 2 个幸存者。",H2:"H2 主组安全成功最高 12/256。曾推到目标与安全守到回合末的差异很大。",H3:"H3 第 17 回合更换全部接线。重排前后四回合主组分别通过 35 与 26 次，仍有隐模态变化。"}[d]);
}
for(const t of [0,4,8,16,32]){let b=document.createElement('button');b.textContent=t*100/32+"%";b.onclick=()=>{get("scrub").value=t;show()};get("budgets").appendChild(b)}
function showTests(){
 get('tests').innerHTML=holm.filter(r=>r.metric===get('hyp').value).map(r=>'<tr class="'+(r.significant==="True"?"lead":"")+'">'+[r.domain+" · "+r.against,[r.win,r.loss,r.tie].join(" / "),r.difference,"["+Number(r.ci95_low).toFixed(3)+", "+Number(r.ci95_high).toFixed(3)+"]",Number(r.p_holm).toPrecision(3)].map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("")
}
get("domain").onchange=get("scrub").oninput=show;get("hyp").onchange=showTests;show();showTests();
</script></html>"""


def create(score,out):
    curves=value(score/"curves.csv")
    data=value(score/"holm.csv")
    gen=value(score/"selection.csv")
    forms=json.loads((score/"microscope.json").read_text())
    diag=json.loads((score/"diagnosis.json").read_text())
    plot=growth(curves); spectrum=microscope(gen,forms,diag)
    (out/"curves.svg").write_text(plot)
    (out/"microscope.svg").write_text(spectrum)
    positive=value(score/"sockets.csv")
    negative=value(out/"diagnostic/directions.csv")
    wire=""
    for a,b in zip(positive,negative):
        assert a["shape"]==b["shape"] and a["rewire"]==b["epoch"]
        if a["rewire"]=="1":
            wire+=f'<tr><td>{a["shape"]}</td><td>{float(a["late"]):+.4f}</td><td>{float(b["late"]):+.4f}</td><td>{float(b["same_history_cue_gap"]):+.6f}</td></tr>'
    observations=json.loads((out/"diagnostic/telemetry.json").read_text())['domains']
    meter=""
    for key in DOMS:
        v=observations[key]
        amps=[fmt(v[k]['mean_abs']) if k in v else '—' for k in ('before_or_at_first_hit','strictly_after_first_hit')]
        fields=[key if key!='pasture' else '安逸',f"{v['eligible_ticks']:,}",v['positive_ticks'],v['peak_pressure'],f"{v['rate_floor']*100:.2f}%",*amps]
        meter+='<tr>'+''.join(f'<td>{e}</td>' for e in fields)+'</tr>'
    (out/"evidence.html").write_text(SHELL.replace("@@METER@@",meter).replace("@@WIRE@@",wire).replace("@@GROWTH@@",plot).replace("@@SPECTRUM@@",spectrum)
        .replace("@@DATA@@",json.dumps(curves,separators=(",",":"))).replace("@@TESTS@@",json.dumps(data,separators=(",",":"))))


if __name__=="__main__":
    create(OUT/"score",OUT)
