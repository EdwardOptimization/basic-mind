"""World-level, one-sided randomization. All source assays share one Holm family."""
from design import *
from inference import C,DEN,holm,test
from switch_audit import switch_scores
import math

def rate(name,block,ob,oh,nb,nh,required=True):
    # Swap both counts of a pair. n_total and b_total are invariant.
    # A zero-opportunity pair remains in the randomization; zero total
    # exposure on either side is unidentifiable and therefore cannot pass.
    n0=ob+oh;n1=nb+nh
    left=int(n0.sum());right=int(n1.sum())
    contrast=(ob-nb)*(left+right)-(n0-n1)*int(ob.sum()+nb.sum())
    unit=len(n0)/(2*max(1,left*right))
    assert int(contrast.sum())==2*int(ob.sum()*right-nb.sum()*left)
    r=test(name,block,contrast if left*right else contrast*0,unit,required)
    r.update(n0=left,n1=right,broken0=int(ob.sum()),broken1=int(nb.sum()))
    return r

def contrasts(y):
    rows=[]
    for name in ('solo','pvp'):
        def add(key,block,d,unit=1.,req=True):
            rows.append(test(name+'/'+key,block,d,unit,req))
        def arm(i):
            return group(y,name,i)
        x=arm(0)
        for block,trials in [
                ('senses',(1,2)),('spectrum',(3,4,5,6,14,15,16,18)),
                ('tissue',(7,8,9,10,11,12,13)),('stop',(19,21,27)),
                ('delay',(20,25)),('cable',(26,)),('diagnostics',(29,30,31))]:
            for k in trials:
                a=arm(k);d=x['R'][:len(a)]-a['R']
                add('R/'+ACTIONS[k],block,d,1.,block!='diagnostics')
        add('delayed_R','delay',x['R'])
        live=x['alive']
        hard=x['hard']-2*x['first_hard']
        acid=2*x['first_acid']-x['acid']
        for k,d in [('opening',hard),('avoidance',acid),('balance',hard+acid)]:
            add(k,'adaptation',d*live,1/384)
            add(k+'_unconditional','diagnostics',d,1/384,False)
        rows.append(rate(name+'/brittle_late','adaptation',x['first_broken']*live,x['first_hard']*live,
                         (x['broken']-x['first_broken'])*live,(x['hard']-x['first_hard'])*live))
        for k in (27,6,25,19,21,33):
            a=arm(k); b=x[:len(a)]
            ab=a['broken'];ah=a['hard'];bb=b['broken'];bh=b['hard']
            if k==33:
                ab=ab-a['cal_b'];ah=ah-a['cal_h'];bb=bb-b['cal_b'];bh=bh-b['cal_h']
            rows.append(rate(name+'/brittle/'+ACTIONS[k],'stop',ab,ah,bb,bh,k in (27,33)))
        # Rewiring is a genuine change of the body, not a passive relabelling.
        r=arm(22)
        add('regraft_R','cable',r['R'])
        add('regraft_second_net','cable',r['post_gross'])
        for k in (23,24,32):
            a=arm(k);b=r[:len(a)]
            add('regraft/'+ACTIONS[k],'cable',b['R']-a['R'])
        add('root_recalibration','cable',(r['post_tail_align']-8*r['post_early_align'])*r['alive'],1/(128*1024))
        a=arm(32)
        add('alignment_vs_root_freeze','cable',r['post_tail_align']-a['post_tail_align'],1/(128*1024))
    tr=y['orbit']['tracking']
    for k,v in [('positive',tr[0]),('zero',tr[0]-tr[1]),('permuted',tr[0]-tr[2])]:
        rows.append(test('orbit/'+k,'senses',v,1/(1024*576)))
    for tag in ('B','A'):
        z=y[tag];req=(tag=='B')
        for w in (3,4):
            for metric in ('R','hard'):
                prefix=f'{tag}/W{w}'
                rows.append(test(f'{prefix}/slope/{metric}',tag+'_scaling',C@z[w][metric],1/DEN,req))
                b=deep(y,w)[metric] if req else z[w,[2,3,5]][metric]
                for j,step in enumerate(('16_to_64','64_to_256')):
                    rows.append(test(f'{prefix}/{step}/{metric}',tag+'_scaling',b[j+1]-b[j],1.,req))
        for key in ('R','hard'):
            rows.append(test(f'{tag}/W4_vs_W1/{key}',tag+'_interaction',C@(z[4][key]-z[1][key]),1/DEN,req and key=='R'))
        for w,h in ((4,2),(2,0)):
            rows.append(test(f'{tag}/W{w}_vs_W{h}/N768',tag+'_interaction',
                             z[w,-1]['cell_ticks']-z[h,-1]['cell_ticks'],1/T,req))
    for w in range(5):
        d=y['B'][w,-1]['R']-y['A'][w,-1]['R']
        for q in (1,-1):
            rows.append(test(f'W{w}/'+('B_minus_A' if q==1 else 'A_minus_B'),'between',q*d,1.,False))
    return rows

def grade(y,swraw):
    rows=contrasts(y)
    sw=switch_scores(swraw,rows)
    holm(rows)
    def part(key):
        b=[x for x in rows if x['required'] and x['block']==key]
        missing=[x['name'] for x in b if not x['pass']]
        assert len(b)
        return dict(total=len(b),passed=len(b)-len(missing),all=not missing,missing=missing)
    blocks={k:part(k) for k in dict.fromkeys(x['block'] for x in rows if x['required'])}
    n=0
    for item in sw['units']:
        b=[x for x in rows if x['name'].startswith(item['label']+'/')]
        assert len(b)==3
        item['holm_ok']=all(x['pass'] for x in b)
        n+=int(item['holm_ok'] and item['ok'])
    sw['joint_hits']=n
    morph={}
    for tag in ('B','A'):
        v=y[tag][:,-1]
        avg=v['cell_ticks'].mean(1)/T;pk=v['peak'].max(1)
        ok=avg[0]<8 and v[0]['alive'].min()==1 and avg[4]>=96 and pk[4]>=140
        morph[tag]=dict(N768=avg.tolist(),peak=pk.tolist(),alive=v['alive'].sum(1).tolist(),passed=bool(ok))
    g=dict(family=len(rows),holm_hits=sum(x['pass'] for x in rows),blocks=blocks,morphology=morph,
           required=sum(x['required'] for x in rows),required_hits=sum(x['pass'] and x['required'] for x in rows),
           switch_joint=n,science_conjunction=all(x['all'] for x in blocks.values()) and morph['B']['passed'] and n>=4)
    return rows,g,sw
