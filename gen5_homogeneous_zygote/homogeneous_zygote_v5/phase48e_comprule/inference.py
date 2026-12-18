"""Preregistered complete-unit gates. All formal samples are paired worlds."""
import math
import numpy as np
from layout import REFS,HAND,SH,IN,COMP,SCALE,CRIT,LOADS,UNITS,comp_key,scale_key
from guard import canonical

GATE_COLUMNS={
'intervals.csv':('family','unit','component','m','t_critical','df','mean_pp','se_world','lower','upper',
                 'one_sided_requirement','threshold_pp','zero_var','positive_clusters','component_result'),
'point_gates.csv':('family','unit','check','estimate','op','threshold','pass'),
'cluster_signs.csv':('family','unit','cluster','component','mean_pp','positive','same_cluster_all_positive'),
'units.csv':('family','unit','eligible','criteria','joint_gate','can_confirm','n_components',
             'n_excluded','n_points_failed','n_simultaneous_positive_clusters','n_clusters')}

def interval(x,t,threshold,anti=False):
    # Every P0 component is a multiple of 1/8 pp prior to panel averaging.
    assert x.shape in ((1,128),(6,128)) and np.all(x*8==np.rint(x*8))
    code=np.rint(8*x).astype(np.int64).sum(0)
    delta=code.astype(float)/(8*x.shape[0])
    constant=bool((code==code[0]).all())
    theta=float(delta.mean())
    se=0. if constant else float(delta.std(ddof=1)/math.sqrt(128))
    ll,ul=theta-t*se,theta+t*se
    if anti:
        ok=theta<=0 if constant else ul<=threshold
        verdict='pass' if ok else 'not_passed'
    elif constant:verdict='undecided'
    elif ll>=threshold:verdict='pass'
    elif ul<threshold:verdict='excluded'
    else:verdict='undecided'
    return dict(mean=theta,se=se,lower=ll,upper=ul,zero_var=constant,threshold=threshold,
        op='<=' if anti else '>=',result=verdict)

class Gates:
    def __init__(self):
        self.rows={k:[] for k in GATE_COLUMNS}
        self.units={}
    def begin(self,family,unit):
        self.family=family
        self.name=unit
        self.items=[]
        self.points=[]
        self.values=[]
    def ci(self,label,samples,margin,anti=False):
        m,t=CRIT[self.family]
        a=interval(samples,t,margin,anti)
        self.values.append(samples)
        self.items.append(dict(component=label,**a))
        self.rows['intervals.csv'].append([self.family,self.name,label,m,t,127,a['mean'],a['se'],a['lower'],
            a['upper'],a['op'],margin,int(a['zero_var']),int((samples.mean(1)>0).sum()),a['result']])
    def point(self,label,x,threshold,op='>='):
        v=float(np.mean(x))
        assert math.isfinite(v)
        ok={'>=':v>=threshold,'<=':v<=threshold,'>':v>threshold,'==':v==threshold}[op]
        self.points.append(dict(check=label,estimate=v,threshold=threshold,op=op,passed=ok))
        self.rows['point_gates.csv'].append([self.family,self.name,label,v,op,threshold,int(ok)])
    def end(self,eligible=True):
        assert self.name not in self.units
        cluster_values=np.stack(self.values).mean(2)
        positive=np.all(cluster_values>0,axis=0)
        joint=int(positive.sum())
        clusters=len(positive)
        if self.family.startswith('F_auto'):
            assert clusters==6
            self.point('same_clusters_joint_positive',joint,4)
        for k in range(clusters):
            for j,x in enumerate(self.items):
                v=cluster_values[j,k]
                self.rows['cluster_signs.csv'].append([self.family,self.name,k,x['component'],v,int(v>0),int(positive[k])])
        excluded=sum(x['result']=='excluded' for x in self.items)
        failures=sum(not p['passed'] for p in self.points)
        passed=all(x['result']=='pass' for x in self.items) and not failures
        if self.name=='L1_Ref':result='pass' if passed else 'not_passed'
        else:result='pass' if passed else 'joint_requirement_excluded' if excluded else 'undecided'
        status=result if eligible else 'descriptive_only'
        self.rows['units.csv'].append([self.family,self.name,int(eligible),result,status,int(passed and eligible),
             len(self.items),excluded,failures,joint,clusters])
        self.units[self.name]=dict(family=self.family,eligible=eligible,criteria=result,status=status,passed=passed and eligible,
                joint_positive=joint,n_clusters=clusters,components=self.items,points=self.points)
        return passed and eligible

def gate(panel,integrity,locked=None):
    g=Gates()
    ref='L1_Ref'
    g.begin(ref,ref)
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
    eligible=UNITS if locked is None else locked
    def inspect(key):return key in eligible or (key=='F_hand' and not eligible)
    def scale(name,m,h,l):
        return (get(name,h,m)-get(name,l,m),demo(name,h,m)-demo(name,l,m))
    if inspect('F_hand'):
        g.begin('F_hand','F_hand')
        g.ci('demo.M24.N36',demo(HAND,36,24),30)
        g.ci('DiD.M24.N36',did(HAND,36,24),30)
        for (m,h,l),margin,net in zip(SCALE,(20,20,15,10),(15,15,10,5)):
            step,interaction=scale(HAND,m,h,l)
            g.ci(f'scale.M{m}.N{h}-{l}',step,margin)
            g.ci(f'net.M{m}.N{h}-{l}',interaction,net)
        for condition,e in [('Mismatch','Sh'),('Limited','In_draw')]:
            g.point(f'{condition}.{e}.neg8',get(HAND,36,24,condition,e,'neg_8'),90)
            g.point(f'{condition}.{e}.alive',get(HAND,36,24,condition,e,'alive'),95)
        g.point('P0.minus_same_fee_PureClone',get(HAND,36,24)-get(HAND,36,24,clone=1),30)
        g.point('FirstChoice_pre',get(HAND,36,24,field='FirstChoice_pre'),90)
        g.end(l1 and 'F_hand' in eligible)
    for n,m in COMP:
        key=comp_key(n,m)
        if not inspect(key):continue
        g.begin('F_auto_comp',key)
        g.ci('demo',demo(SH,n,m),10)
        g.ci('DiD',did(SH,n,m),10)
        g.ci('train',demo(SH,n,m)-demo(IN,n,m),10)
        g.point('survival_demo',demo(SH,n,m,field='alive'),-5)
        g.point('FirstChoice_pre_demo',demo(SH,n,m,field='FirstChoice_pre'),0,'>')
        g.end(l1)
    for m,h,l in SCALE:
        key=scale_key(m,h,l)
        if not inspect(key):continue
        g.begin('F_auto_scale',key)
        delta,net=scale(SH,m,h,l)
        g.ci('scale',delta,5)
        g.ci('scale_net',net,5)
        g.point('high_demo',demo(SH,h,m),10)
        g.point('high_minus_PureClone',get(SH,h,m)-get(SH,h,m,clone=1),5)
        g.point('low_survival',get(SH,l,m,field='alive'),90)
        g.point('low_touch',get(SH,l,m,field='touch'),90)
        g.point('survival_hi_lo',get(SH,h,m,field='alive')-get(SH,l,m,field='alive'),-5)
        g.point('FirstChoice_pre_hi_lo',get(SH,h,m,field='FirstChoice_pre')-get(SH,l,m,field='FirstChoice_pre'),0,'>')
        g.end(l1)
    if locked is None:
        assert set(g.units)=={ref,*UNITS}
        for family,(m,t) in CRIT.items():
            assert sum(x[0]==family for x in g.rows['intervals.csv'])==m
    passed=[name for name in eligible if g.units[name]['passed']]
    return canonical(dict(L1_Ref=l1,qualified=passed,results=g.units)),g.rows

