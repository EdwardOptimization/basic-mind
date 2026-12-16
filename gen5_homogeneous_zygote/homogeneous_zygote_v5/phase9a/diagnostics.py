"""Descriptive decomposition from the sealed tape. No policy calls or extra tests."""
import io,sys
import numpy as np
from stats import ratio,text,csvtext,energy,describe
from design import ACTIONS,CAPS,group,deep,bins,load
from protocol import OUT,authorized,BASE

def transfer(r,s):
    # Calculate the change in absolute fractures in two terms. Exposure is
    # the number of resolved contact outcomes, including successful releases.
    f0,h0,f1,h1=map(int,(r['broken'].sum(),r['hard'].sum(),s['broken'].sum(),s['hard'].sum()))
    n0,n1=f0+h0,f1+h1
    p0,p1=ratio(f0,n0),ratio(f1,n1)
    d=dict(old_n=n0,new_n=n1,old_broken=f0,new_broken=f1,old_rate=p0,new_rate=p1,
           change=f1-f0,delta_rate=None,exposure_term=None,rate_term=None)
    if n0*n1:
        a=(n1-n0)*(p0+p1)/2
        b=(p1-p0)*(n0+n1)/2
        assert abs(a+b-f1+f0)<1e-8
        d.update(delta_rate=p1-p0,exposure_term=a,rate_term=b)
    return d

def paired(a,b):
    assert np.array_equal(a['stamp'],b['stamp'])
    z=energy(a);v=energy(b)
    d=dict(n=len(a),mean_R=z['R'],other_R=v['R'],opened=int(a['hard'].sum()),
           other_opened=int(b['hard'].sum()),alive=int(a['alive'].sum()),other_alive=int(b['alive'].sum()))
    for k in v:d['delta_'+k]=z[k]-v[k]
    assert abs(sum(z[k]-v[k] for k in v if k!='R')-d['delta_R'])<1e-6
    return d

def segment(a):
    x={}
    for k in ('hard','broken'):
        x[k]=a['first_'+k]
    return transfer(x,{key:a[key]-x[key] for key in x})

def paths(a):
    # Large stocks are not free: report gross receipts, actual charges and deaths.
    x=[]
    for w in (0,1,2,3,4):
        z=a[w,-1]
        u=energy(z)
        names='hard acid broken taste soft'.split()
        x.append(dict(world='W'+str(w),n=len(z),N768=np.mean(z['cell_ticks'])/768,
                      reserve=float(z['energy'].mean()),initial=131072,
                      splits_per_life=float(z['births'].mean()),deaths_per_life=float(z['deaths'].mean()),
                      mean_synthesis=float(z['births'].mean()*320),
                      mean_recycled=float(z['recycled'].mean()*160),
                      mean_cell_rent=float(z['cell_ticks'].mean()*1.5),
                      mean_other_cost=float((z['rent']-z['births']*320+z['recycled']*160-z['cell_ticks']*1.5).mean()),
                      mean_base=float(4*z['steps'].mean()),
                      dead=int(len(z)-z['alive'].sum()),profit=int((z['R']>0).sum()),
                      **{k:int(z[k].sum()) for k in names}, **u))
    return x

def reports(y):
    out={}
    routes=[]; pairs=[]; expansion=[]; fracture=[]; commute=[]; encounter=[]
    for name in ['solo','pvp']:
        a=group(y,name)
        rew=group(y,name,22)
        for i,arm in enumerate(ACTIONS):
            if not i:continue
            b=group(y,name,i)
            ref=(rew if i in (23,24,32) else a)[:len(b)]
            assert len(ref)==len(b)
            pair=dict(arena=name,contrast='Rewire' if i in (23,24,32) else 'Natural-B',other=arm)
            pairs.append({**pair,**paired(ref,b)})
            if i in (6,19,20,21,25,27,33):
                c=ref.copy()
                if i==33:
                    b=b.copy()
                    for t in (b,c):
                        t['hard']-=t['cal_h'];t['broken']-=t['cal_b']
                fracture.append({**pair,**transfer(b,c)})
        for tag,m in [('all',a),('surviving',a[a['alive']==1])]:
            fracture.append(dict(arena=name,contrast='late_'+tag,other='early_'+tag,**segment(m)))
        for k in [0,6,19,20,21,25,27,33]:
            z=group(y,name,k)
            for w in (3,4):
                r=z[z['history']==w]
                sb=describe(r)
                encounter.append(dict(arena=name,arm=ACTIONS[k],world='W'+str(w),
                   any_shell=int((r['cracks']>0).sum()),any_result=int(((r['hard']+r['broken'])>0).sum()),
                   none=int(((r['hard']+r['broken'])==0).sum()),**sb))
        for q in [22,23,24,32]:
            z=group(y,name,q)
            for w in (3,4):
                d=z[z['history']==w]
                a0=int(d['first_alive'].sum())
                assert np.all(d['first_alive']>=d['alive'])
                routes.append(dict(arena=name,arm=ACTIONS[q],world='W'+str(w),n=len(d),
                    alive_at_change=a0,survivors=int(d['alive'].sum()),after=int((d['post_gross']>0).sum()),
                    post_net=float(d['post_gross'].mean()),first=float(d['first_e'].mean()-131072),
                    second_hard=int((d['hard']-d['first_hard']).sum()),R=float(d['R'].mean()),
                    aligned_start=float(d['post_early_align'].mean()/(16*1024)),
                    aligned_tail=float(d['post_tail_align'].mean()/(128*1024))))
        for i in [19,20,25,27]:
            b=group(y,name,i)
            for delay in range(2,7):
                which=(b['tds']+b['tda'])==delay
                if not np.any(which): continue
                c=a[:len(b)][which];z=b[which]
                commute.append(dict(arena=name,other=ACTIONS[i],ds_plus_da=delay,
                                  **paired(c,z),**transfer(z,c)))
    for w in (3,4):
        m=deep(y,w)
        for i in (0,1):
            a,b=m[i+1],m[i]
            assert np.all(a['stamp']==b['stamp'])
            bounds=[16,64,256]
            expansion.append(dict(world='W'+str(w),lower=bounds[i],upper=bounds[i+1],
              changed=int((a['digest_lo']!=b['digest_lo']).sum()),
              reached_lower=int((b['peak']==bounds[i]).sum()),
              exceeded=int((a['peak']>bounds[i]).sum()),**paired(a,b),**transfer(b,a)))
    out['contact_accounting.csv']=csvtext(fracture)
    out['contact_by_reef.csv']=csvtext(encounter)
    out['control_budget.csv']=csvtext(pairs)
    out['delay_pairs.csv']=csvtext(commute)
    out['regraft_by_reef.csv']=csvtext(routes)
    out['growth_budget.csv']=csvtext(expansion)
    out['tissue_cost.csv']=csvtext(paths(y['B']))
    # These quantities are structural bounds, not an external experiment.
    out['tax_units.json']=text(dict(initial=131072,split=320,split_fraction=320/131072,base=4,
           cell_rent=1.5,cell_to_base=3/8,edge_rent=1/16,recovered_per_eligible_death=160,
           empty_tissue=[dict(N=k,alive_768_cost=768*(4+1.5*k),growth_from_one=(k-1)*320,
                              lower_static_budget=(k-1)*320+768*(4+1.5*k)) for k in CAPS]))
    return out

def main():
    dna=authorized()
    p=bins(dna,BASE)
    y=load((OUT/'worlds.i64').read_bytes(),p)
    for name,data in reports(y).items():
        with (OUT/'score'/name).open('x') as z:z.write(data)
if __name__=='__main__':main()
