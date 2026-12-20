"""Paired seed-level inference. All intervals are marginal."""
import numpy as np
from scipy import stats
import pandas as pd

arms = ['StreamLowD','Dense1032','Explore-Frozen','Frozen-Base']
seeds = list(range(201,217))
tests = [(arm,m) for arm in [arms[2],arms[3],arms[1]] for m in ('late_v','late_c')] + [('early','late_v')]

def signed(d):
    x = d[d!=0]
    ranks = stats.rankdata(abs(x))
    bound = min(ranks[x>0].sum(),ranks[x<0].sum())
    sums = np.zeros(1)
    for r in ranks:
        sums = np.r_[sums,sums+r]
    return min(1.,2*np.mean(sums<=bound))

def holm(p):
    ix = np.argsort(p)
    out = np.empty(7)
    out[ix] = np.minimum(1,np.maximum.accumulate(np.asarray(p)[ix]*np.arange(7,0,-1)))
    return out

def contrasts(df):
    groups = [df[df.arm==a].set_index('seed').loc[seeds] for a in arms]
    rows = []
    for j,(control,m) in enumerate(tests,1):
        d = (groups[0][m] - (groups[0].early_v if control=='early' else groups[arms.index(control)][m])).to_numpy(float)
        assert d.shape==(16,) and np.isfinite(d).all()
        avg = d.mean()
        half = stats.t.ppf(.975,15)*stats.sem(d)
        p = stats.ttest_1samp(d,0).pvalue if np.ptp(d) else float(avg==0)
        rows.append(dict(test=j,control=control,metric=m,delta=avg,lo=avg-half,hi=avg+half,
                         positive=sum(d>0),ties=sum(d==0),p_t=p,p_w=signed(d)))
    out = pd.DataFrame(rows)
    for k in 'tw':
        out['holm_'+k] = holm(out['p_'+k])
    out['win'] = (out.delta>0)&(out.holm_t<.05)&(out.holm_w<.05)
    return out
