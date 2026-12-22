import runtime
from pathlib import Path
import json
def read(name):return json.loads(Path('results',name+'.json').read_text())
W=[1024,2048,4096,8192,16384]
def combine():
    base=[read(f'bench{n}_{w}') for w in W for n in (16,20)]
    fused=[read(f'fusedbench{n}_{w}') for w in W for n in (16,20)]
    physics={f'{p}{n}':read(f'{p}{n}') for p in ('native','warp','fusedwarp') for n in (16,20)}
    exc=[v for r in physics.values() for v in r['streams']]
    math=read('math')
    g=math['groups']
    aerr={a:max(i['max_abs_action'] for i in g if i['arm']==a) for a in 'ABCD'}
    perr=max(i['perm'] for i in g)
    scale=max(max(u) for i in g for u in i['scale_relL2_self_target_E'].values())
    valid=all(i['rank']==6 and i['U']>.98 and not i['warning_bits'] for i in exc)
    valid&=all(not r.get('nonfinite',0) and not r.get('overflow_bits',0) for r in physics.values())
    valid&=all(physics[f'native{n}']['injury']['max_abs']==0 for n in (16,20))
    static=read('static')
    valid&=static['steps']==1 and static['nu']==24 and not static['penetration'] and not static['warnings']
    hard=max(aerr.values())<1e-5 and perr<1e-15 and scale<.01 and math['spread']<1e-10 and min(math['local_total'])>0
    hard&=all(math[k]==0 for k in ('v_full_state_gpu','v_full_state_cpu','silent','drift','odd'))
    hard&=all(i['active_mismatch']==0 for i in g)
    bench_ok=all(not (b['overflow_bits'] or b['nonfinite'] or b['brain_flags']) and b['brain_finite'] and
                 b['peak_global_contacts']<b['naconmax'] and b['peak_constraints']<b['njmax'] and b['U']>.98 for b in base+fused)
    def cost(data):
        rows=[]
        for w in W:
            a,b=[i for i in data if i['W']==w]
            t=4*4096*36000*(1/a['Msteps_s']+1/b['Msteps_s'])/1e6
            rows.append(dict(W=w,minutes_60=t,minutes_75=t*1.25))
        return rows
    projections=cost(fused)
    best=min(projections,key=lambda r:r['minutes_60'])
    budget=best['minutes_60']<=75
    status='GO' if valid and hard and bench_ok and budget else ('STOP_BUDGET_GAP' if valid and hard and bench_ok and 75<best['minutes_60']<=90 else 'STOP')
    return dict(stage='S2-H0-Pre',status=status,generations_started=0,champions=0,blind_trials=0,hand24_static=static,
                software=dict(mujoco='4.2.0',mujoco_warp='4.2.0',warp='1.20.1',gpu='RTX 5080',dt=.005,ctrl_Hz=50,cone_native=1,cone_warp=0),
                gates=dict(physics=valid,mathematics=hard,bench_integrity=bench_ok,automatic_budget=budget),
                extrema=dict(min_U=min(i['U'] for i in exc),min_rank=min(i['rank'] for i in exc),action_max=aerr,permutation=perr,scale_relative_L2=scale,
                             local_spread=math['spread'],native_cut_joint_substeps=sum(physics[f'native{n}']['injury']['substep_joint_checks'] for n in (16,20))),
                physics=physics,math=math,recruitment_diagnostic=read('recruitment'),baseline=base,optimized=fused,
                rejected_tight_buffer=dict(reason='BROADPHASE overflow, Hand16 W=2',records=[read('optwarp16'),read('optwarp20'),read('optbench16_16384')]),
                budget=dict(arms=4,candidates_per_arm=4096,training_bodies=2,seconds_per_life=180,substeps_per_life=36000,
                    substeps_60=70778880000,auto_go_max_minutes=75,mandatory_stop_above_minutes=90,excludes='host updates, transfers, compilation, replay',
                    baseline=cost(base),optimized=projections,best=best))
if __name__=='__main__':
    d=combine()
    Path('results/gate0_preflight.json').write_text(json.dumps(d,indent=2,allow_nan=False))
    print(d['status'],d['gates'],d['budget'])
