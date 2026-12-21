"""Format the locked metrics for REPORT.md. No fitting, selection or simulation."""
import json
from pathlib import Path
from analyze import read,tests,names
s=json.loads(Path('results/summary.json').read_text())
arms=list(s['gates'])
short=dict(zip(arms,['零样本','BPTT 校准','随机校准','E3','仅探索','底座','重复 1','重复 2']))
cn=dict(zip(tests,['前膝','后膝','增益','Crawler6']))
g={(v['arm'],v['test']):v for v in s['groups']}
def table(header,body):
    h=header.split('|')
    return '\n'.join(['|'+header+'|','|:---|'+'---:|'*(len(h)-1)]+['|'+'|'.join(map(str,v))+'|' for v in body])
def successes():
    return table('臂|前膝|后膝|增益|Crawler6|四场总数 /96|前膝 T≤150|后膝 T≤150',
                 [[short[a],*[f"{g[a,z]['success']} ({g[a,z]['success']/24:.1%})" for z in tests],s['gates'][a]['successes'],g[a,'front']['stable'],g[a,'rear']['stable']] for a in arms])
def pz():
    return table('臂与场景|母体翻倒|在线 pre|P|Z|P−Z [95% 区间]|P 活动率',
              [[short[a]+' · '+cn[k],v['falls'],f"{v['pre']:.2f}",f"{v['P']:.2f}",f"{v['Z']:.2f}",f"{v['PZ']:+.2f} [{v['PZ_lo']:.2f}, {v['PZ_hi']:.2f}]",f"{v['P_active']/1500:.1%}"] for a in arms for k in tests for v in [g[a,k]]])
def curve():
    rows=[]
    for a in arms:
        for k in tests[:2]:
            q=[v for v in s['curves'] if v['arm']==a and v['test']==k]
            rows.append([short[a]+' · '+cn[k],*[f"{v['hits']} / {v['speed']:.1f}" for v in q],g[a,k]['stable'],g[a,k]['censored']])
    return table('臂与场景|30 s|60 s|90 s|150 s|210 s|T≤150|删失',rows)
def safety():
    rows=[]
    for a in arms:
        q=[g[a,k] for k in tests]
        d=[r for r in q if 'delay_max' in r]
        rows.append([short[a],'/'.join(f"{x['healthy']:.1f}" for x in (q[0],q[3])),
                     '/'.join(str(int(sum(r[k] for r in q))) for k in ('awake','storm','prefix_writes','prefix_diff')),
                     '/'.join(str(int(r['delay_max'])) for r in d),'/'.join(str(int(r['upr_max'])) if r['upr_max'] is not None else '—' for r in d),
                     str(sum(x['delay_late'] for x in d))+' / '+str(sum(x['upr_late'] for x in d)),
                     str(sum(x['inactive'] for x in q)),f"{max(x['p99'] for x in q):.5f}" if any(r['p99'] for r in q) else '—',f"{max(x['all99'] for x in q):.5f}"])
    return table('臂|健康均速 Q/C|健康开门/风暴开门/写/动作差|最大修复 ms|直立最大 ms|超时 全/直立|无活动|最慢活动 p99 ms|最慢全拍 p99 ms',rows)
def unit():
    return table('冻结包|组数|活动组|动作|头及均值|四态|OU|迹|奇/零',
             [[k,r['tests'],r['active'],*[f"{r[x]:.3g}" for x in ['action','head_stats','synapse','ou','elig']],'0 / 0'] for k,r in s['unit'].items()])
def targets():
    return table('相对 E3|独赢|平|独输|净差|单侧 p|Holm p',[[cn[r['test']]+(' 成功' if r['metric']=='P_ok' else ' T≤150'),r['wins'],r['ties'],r['losses'],f"{r['mean']:+.1%}",f"{r['p']:.5f}",f"{r['holm']:.5f}"] for r in s['decision']['targets']])
if __name__=='__main__':
    for f in (successes,targets,curve,pz,safety,unit):print(f(),'\n')
