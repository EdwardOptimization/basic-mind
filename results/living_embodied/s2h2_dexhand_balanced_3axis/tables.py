import runtime,csv,json
from pathlib import Path
import numpy as np
def load(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def js(name):return json.load(open('results/'+name+'.json'))
def table(data):
    print('|'+'|'.join(data[0])+'|')
    print('|'+'|'.join(['---']*len(data[0]))+'|')
    for r in data[1:]:print('|'+'|'.join(map(str,r))+'|')
def pct(x):return f'{100*x:.2f}%'
def fmt(x):return f'{x:.4f}'
A='ABCD'
E=load('evolution')
if Path('results/summary.csv').exists():
    S={(r['arm'],r['scope']):r for r in load('summary')}
    P={(r['scope'],r['metric'],r['contrast']):r for r in load('paired_holm')}
def v(a,s='All',k='K_read_signed'):return float(S[a,s][k])
def summary():
    def metric(a,s):
        return ' / '.join([fmt(v(a,s)),fmt(v(a,s,'cos_read')),pct(v(a,s,'pass_read'))])
    table([['臂','14 态 K','主轴 K₃','±X','±Y','±Z','8 对角']]+[[a,fmt(v(a)),fmt(v(a,'All','K3')),*[metric(a,s) for s in ['X','Y','Z','Diagonal']]] for a in A])
def training():
    out=[['代','A','B','C','D','快访 X','快访 Y','快访 Z','快访 K₃']]
    for l,h in [(1,1),(11,20),(31,40),(51,60),(71,80),(91,100),(101,110),(111,120),(120,120)]:
        q=E[(l-1)*8:h*8]
        out.append([str(l) if l==h else f'{l}–{h}',*[fmt(np.mean([float(r['score']) for r in q if r['arm']==a])) for a in A],*[fmt(np.mean([float(r[k]) for r in q])) for k in ('X2','Y2','Z2','K_p2')]])
    table(out)
if __name__=='__main__':
    training()
    summary()
