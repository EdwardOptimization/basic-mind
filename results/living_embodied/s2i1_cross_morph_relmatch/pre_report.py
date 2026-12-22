"""Summarize the observed pre-training gate only. Never creates any post-training result."""
import runtime
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from scale_audit import feature, audit
from pipeline import dump

raw=json.loads(Path('raw/pre.json').read_text())
assert not raw['passed']
rows=audit()
s={}
for a,v in raw['arms'].items():
    pp=list(v['parity'].values())
    def mx(only,field='after_first'):
        return max(r[field] for r in v['scaling'] if only(r['group']))
    joint=lambda k:not k.startswith('teacher_')
    s[a]=dict(reference_max=v['reference_max'],joint_tick0=mx(joint,'tick0'),joint_full=mx(joint,'full'),
        joint_after_first=mx(joint),teacher_f=mx(lambda k:k=='teacher_f'),teacher_E=mx(lambda k:k=='teacher_E'),
        max_action=max(k['action'] for k in pp),max_ATP=max(k['ATP_total'] for k in pp),
        min_ATP=min(min(k['min_cpu'],k['min_gpu']) for k in pp),perm_error=v['perm_error'],imu_error=v['imu_error'])
summary=dict(experiment='S2-I1',status='BLOCKED_PRETRAINING',passed=False,training_generations=0,
    selection_lives=0,blind_lives=0,clones=0,holm_tests_run=0,stage2_opened=False,champions=None,
    pretraining=s,failures=raw['failures'])
dump('results/summary.json',summary)
dump('results/audit.json',dict(**summary,verify_exit=1,gate_reproduced=True,device='NVIDIA GeForce RTX 5080',
    raw_bytes=sum(f.stat().st_size for f in Path('raw').iterdir()),
    max_independent_difference=max(r['max_cpp_difference'] for r in rows),
    fixture='S2-I0 gates.fixture(n), training clip n % 12, ticks 0..255',strict_limit=.02,
    cpu_readonly_max_diff=0,gate_details='raw/pre.json',verification_log='logs/verify.log'))
print(json.dumps(s,indent=2))
fig,(left,right)=plt.subplots(1,2,figsize=(10,3.7),layout='constrained',gridspec_kw={'width_ratios':[1,1.3]})
ink='#183046'
plt.rcParams.update({'text.color':ink})
for ax in [left,right]:
    ax.spines[['right','top','left']].set_visible(False)
    ax.spines['bottom'].set_color('#cad4db')
    ax.tick_params(length=0,pad=6,colors=ink)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e5edf0')
for k,c in enumerate(['#147977','#6b95ba']):
    vals=[r['error'] for r in rows[k::2]]
    bars=left.bar(np.arange(3)+(k-.5)*.35,vals,width=.32,color=['#bf482e' if x>=.02 else c for x in vals])
    left.bar_label(bars,labels=[f'{x:.4%}' for x in vals],padding=4,fontsize=8)
left.axhline(.02,color='#bf482e',lw=1,ls='--')
left.set_ylim(0,.024)
left.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
left.set_xticks(range(3),['6 ch','8 ch','12 ch'])
left.set_xlabel('0.1×  /  10×   per fixture',labelpad=9)
left.set_title('A    Relative L2 of f   ·   ticks 1–255',loc='left',fontsize=11,weight='bold',pad=12)
x=np.load('raw/demos_train.npz')['s_other'][6,:256]
diff=feature(x,.1)-feature(x,1.)
q=np.cumsum((diff[1:]**2).sum(-1))/(diff**2).sum()
right.plot(np.arange(1,256),q,lw=2,color='#147977')
right.set_xscale('log')
right.set_xticks([1,2,5,10,25,50,100,255],[1,2,5,10,25,50,100,255])
right.set_ylim(-.02,1.06)
right.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
right.scatter(10,q[9],color='#bf482e',zorder=5)
right.annotate(f'{q[9]:.3%} by tick 10',xy=(10,q[9]),xytext=(14,.68),arrowprops={'arrowstyle':'->','color':ink},color=ink)
right.set_xlabel('Tick   ·   log scale',labelpad=9)
right.set_title('B    Cumulative squared error   ·   6 ch, 0.1×',loc='left',fontsize=11,weight='bold',pad=12)
fig.suptitle('S2-I1    /    RelBrain     •     Pre-training gate only',x=.015,ha='left',weight='bold',color=ink,fontsize=14)
fig.savefig('figures/pretraining_gate.png',dpi=240)
