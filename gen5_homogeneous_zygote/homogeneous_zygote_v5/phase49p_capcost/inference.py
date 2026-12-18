"""Pre-registered confidence families. Pair subworlds before estimating uncertainty."""
import math
import numpy as np
from guard import canonical
from layout import REFS,REF,HAND,CAP,SCALE,CRIT,LOADS,UNITS,PAY
from continuous import paired,H36,H16,CL,SH,IND,CONDITIONS

GATE_COLUMNS={
    'intervals.csv':('family','unit','component','unit_of_measure','m','t_critical','df','n_base','missing_worlds',
           'mean','se_world','lower','upper','requirement','threshold','zero_var','component_result'),
    'components_world.csv':('unit','component','world','paired_value'),
    'point_gates.csv':('family','unit','check','estimate','op','threshold','pass'),
    'units.csv':('family','unit','eligible','raw_joint','status','pass','n_components','n_excluded','n_points_failed')}

def interval(x,t,threshold,anti=False):
    x=np.asarray(x,dtype=float).reshape(128)
    bad=128-int(np.isfinite(x).sum())
    attr=dict(missing=bad,threshold=threshold,op='<=' if anti else '>=')
    if bad:
        return dict(mean=None,se=None,lower=None,upper=None,zero_var=None,result='undecided',**attr)
    constant=bool((x==x[0]).all())
    theta=float(x[0] if constant else x.mean())
    se=0. if constant else float(x.std(ddof=1)/math.sqrt(128.))
    low,high=theta-t*se,theta+t*se
    if constant:out='pass' if anti and theta<=0 else 'undecided'
    elif anti:out='pass' if high<=threshold else ('excluded' if low>threshold else 'undecided')
    else:out='pass' if low>=threshold else ('excluded' if high<threshold else 'undecided')
    return dict(mean=theta,se=se,lower=low,upper=high,zero_var=constant,result=out,**attr)

def display(x):
    return 'NA' if x is None or not math.isfinite(x) else x

class Gates:
    def __init__(self):
        self.rows={k:[] for k in GATE_COLUMNS}
        self.units={}
    def begin(self,family,unit):
        self.family=family
        self.name=unit
        self.items=[]
        self.points=[]
    def ci(self,label,samples,margin,anti=False,measure='pp'):
        m,t=CRIT[self.family]
        x=np.asarray(samples).reshape(128)
        if measure=='pp':
            assert np.array_equal(x*16,np.rint(x*16))
        a=interval(x,t,margin,anti)
        self.items.append(dict(component=label,measure=measure,**a))
        self.rows['intervals.csv'].append([self.family,self.name,label,measure,m,t,127,128,a['missing'],
            *(display(a[k]) for k in ('mean','se','lower','upper')),a['op'],margin,
            'NA' if a['zero_var'] is None else int(a['zero_var']),a['result']])
        self.rows['components_world.csv'].extend([self.name,label,w,display(v)] for w,v in enumerate(x))
    def point(self,label,x,threshold,op='>='):
        v=float(np.mean(x))
        assert math.isfinite(v)
        ok={'>=':v>=threshold,'<=':v<=threshold,'>':v>threshold,'==':v==threshold}[op]
        self.points.append(dict(check=label,estimate=v,threshold=threshold,op=op,passed=ok))
        self.rows['point_gates.csv'].append([self.family,self.name,label,v,op,threshold,int(ok)])
    def end(self,eligible=True):
        assert self.name not in self.units
        if self.name in (REF,CAP):assert len(self.items)==10
        failed=sum(not p['passed'] for p in self.points)
        excluded=sum(a['result']=='excluded' for a in self.items)
        passed=all(a['result']=='pass' for a in self.items) and not failed
        if self.name==REF:joint='pass' if passed else 'not_passed'
        else:
            dependency=(self.name==PAY[3] and self.units[PAY[0]]['criteria']=='joint_requirement_excluded')
            joint='pass' if passed else ('joint_requirement_excluded' if excluded or dependency else 'undecided')
        status=joint if eligible else 'descriptive_only'
        self.rows['units.csv'].append([self.family,self.name,int(eligible),joint,status,int(passed and eligible),
                                      len(self.items),excluded,failed])
        self.units[self.name]=dict(family=self.family,eligible=eligible,criteria=joint,status=status,
                            passed=bool(passed and eligible),components=self.items,points=self.points)
        return bool(passed and eligible)

def gate(panel,integrity,b,locked=None):
    g=Gates()
    eligible=list(UNITS if locked is None else locked)
    assert len(eligible)==len(set(eligible))
    assert set(eligible)<=set(UNITS) and (PAY[3] not in eligible or PAY[0] in eligible)
    g.begin(REF,REF)
    get=panel.get
    demo=panel.demo
    did=panel.did
    comp='CompRef'
    for m in LOADS:
        g.ci(f'CompRef.demo.M{m}',demo(comp,1,m),30)
        g.ci(f'CompRef.DiD.M{m}',did(comp,1,m),30)
    for name in REFS[1:5]:
        g.ci(name+'.demo.M24',demo(name,1,24),10,True)
    for m in LOADS:
        for kind,env in [('Full_Sh','Sh'),('Full_In','In_draw'),('Seen','Sh')]:
            g.point(f'ReplayMem.M{m}.{kind}.P0',get('ReplayMem',1,m,kind,env),85)
        g.point(f'CompRef.M{m}.Mismatch.P0',get(comp,1,m,'Mismatch'),10,'<=')
        g.point(f'CompRef.M{m}.Mismatch.neg8',get(comp,1,m,'Mismatch',field='neg_8'),90)
        g.point(f'CompRef.M{m}.Mismatch.alive',get(comp,1,m,'Mismatch',field='alive'),95)
    g.point('byte_equal_prefix_and_shared_snapshot',int(integrity['pre_chemistry_steps_checked']>=integrity['physical_pairs']>0),1,'==')
    l1=g.end()
    if CAP in eligible:
        g.begin(CAP,CAP)
        g.ci('demo.M24.N36',demo(HAND,36,24),30)
        g.ci('DiD.M24.N36',did(HAND,36,24),30)
        for (m,h,l),margin,net in zip(SCALE,(20,20,15,10),(15,15,10,5)):
            g.ci(f'scale.M{m}.N{h}-{l}',get(HAND,h,m)-get(HAND,l,m),margin)
            g.ci(f'net.M{m}.N{h}-{l}',demo(HAND,h,m)-demo(HAND,l,m),net)
        for condition,e in [('Mismatch','Sh'),('Limited','In_draw')]:
            g.point(f'{condition}.{e}.neg8',get(HAND,36,24,condition,e,'neg_8'),90)
            g.point(f'{condition}.{e}.alive',get(HAND,36,24,condition,e,'alive'),95)
        for m,h,_ in SCALE:
            g.point(f'P0.minus_same_fee_PureClone.M{m}.N{h}',get(HAND,h,m)-get(HAND,h,m,clone=1),
                    30 if h==36 else 15)
        g.point('FirstChoice_pre',get(HAND,36,24,field='FirstChoice_pre'),90)
        g.end(l1)
    def raw(n,field='E_end',s=SH,u=23):return b[n,s][field][:,u-1]
    def delta(field='E_end',s=SH,lo=H16,u=23):return raw(H36,field,s,u)-raw(lo,field,s,u)
    if PAY[0] in eligible:
        g.begin('F_payback',PAY[0])
        g.ci('E23.Sh.36-16',paired(delta()),200,measure='energy')
        g.ci('E23.DiD.Sh-In_draw',paired(delta()-delta(s=IND)),250,measure='energy')
        g.ci('E23.Sh.36-clone36',paired(delta(lo=CL)),1000,measure='energy')
        for s in CONDITIONS:g.point(f'36.{s}.alive23',paired(raw(H36,'alive',s)),95)
        g.point('36.R_all23',paired(raw(H36,'R_all')),95)
        g.end(l1)
    if PAY[1] in eligible:
        g.begin('F_payback',PAY[1])
        g.ci('F_neg23.Sh.16-36',paired(-delta('F_neg')),8,measure='deliveries')
        g.point('36.R_all23',paired(raw(H36,'R_all')),95)
        g.point('36-16.R_all23',paired(delta('R_all')),-5)
        g.end(l1)
    if PAY[2] in eligible:
        g.begin('F_payback',PAY[2])
        g.ci('S_all_first23.Sh.16-36',paired(-delta('S_all_first')),8,measure='deliveries')
        for tag in (H16,H36):
            g.point(tag+'.R_all23',paired(raw(tag,'R_all')),95)
            g.point(tag+'.all_first16_observed',int(np.isfinite(raw(tag,'S_all_first')).sum()),256,'==')
        g.end(l1)
    if PAY[3] in eligible:
        g.begin('F_payback',PAY[3])
        g.ci('E1.Sh.36-16',paired(delta(u=1)),0,True,measure='energy')
        g.point('same_stage_energy_passed',int(g.units[PAY[0]]['criteria']=='pass'),1,'==')
        g.end(l1)
    assert set(g.units)=={REF,*eligible}
    passed=[k for k in eligible if g.units[k]['passed']]
    return canonical(dict(L1_Ref=l1,units=g.units,passed=passed,eligible=eligible)),g.rows

