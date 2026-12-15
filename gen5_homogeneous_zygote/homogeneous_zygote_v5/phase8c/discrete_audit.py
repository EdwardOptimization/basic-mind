"""Exact lattice sign-flip tails as an independent check, never used for selection or grading."""
from collections import Counter
from math import comb,gcd
from functools import reduce
import numpy as np
from pin import OUT
from protocol import BASE,authorized
from design import layout,load,pooled,deep
from stats import csvtext

def exact(d):
    x=list(map(int,d));sizes=Counter(abs(q) for q in x if q)
    # Flipping any subset with total weight <= the original negative mass
    # gives a statistic at least as large as the observed one.
    neg=sum(-q for q in x if q<0)
    unit=reduce(gcd,sizes,0) or 1
    n=neg//unit
    coeff=[1]
    for value,m in sorted(sizes.items()):
        w=value//unit
        out=[0]*(min(n,len(coeff)-1+m*w)+1)
        for j in range(min(m,n//w)+1):
            factor=comb(m,j)
            for k in range(min(len(coeff),len(out)-w*j)):
                out[k+w*j]+=factor*coeff[k]
        coeff=out
    return sum(coeff)/(1<<sum(sizes.values()))

def audit(y,rows):
    tests={r['name']:r for r in rows}
    results=[]
    def compare(name,d):
        p=exact(d);r=tests[name]
        assert len(d)==r['n'] and r['wins']==int((d>0).sum())
        gap=abs(p-r['p'])
        if (d!=0).sum()<=16:assert gap<1e-13
        results.append(dict(name=name,n=len(d),exact_unadjusted=p,registered_unadjusted=r['p'],
                           registered_Holm=r['holm'],absolute_difference=gap))
    for name in ['solo','pvp']:
        b=pooled(y,name);c=b['alive']
        op=(b['hard']-b['first_hard'])-b['first_hard']
        av=b['first_acid']-(b['acid']-b['first_acid'])
        compare(name+'/opening_rate',op*c)
        compare(name+'/toxic_avoidance',av*c)
        compare(name+'/net_late_minus_early',(op+av)*c)
    for tag in 'BA':
        for mode in (3,4):
            h=deep(y,tag,mode)['hard']
            compare(f'{tag}/W{mode}/16_to_64/hard',h[1]-h[0])
            compare(f'{tag}/W{mode}/64_to_256/hard',h[2]-h[1])
    return csvtext(results)
def run(write=False):
    import json
    p=layout(authorized(),BASE)
    y=load((OUT/'worlds.i64').read_bytes(),p)
    rows=json.loads((OUT/'score/tests.json').read_text())
    result=audit(y,rows)
    doc=OUT/'exact_counts.csv'
    if write:
        with doc.open('x') as f:f.write(result)
    assert result==doc.read_text()
if __name__=='__main__':run(True)
