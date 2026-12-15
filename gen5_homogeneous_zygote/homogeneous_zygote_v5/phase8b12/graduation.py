"""Fixed conjunction. No inference beyond the pre-registered Holm table."""
from stats import *
def verify(save=False):
    rows=json.loads((OUT/'tests.json').read_text())
    passed={r['name']:r['pass'] for r in rows}
    assert len(passed)==71
    def bundle(labels):
        return dict(n=len(labels),passed=sum(passed[l] for l in labels),
                    missing=[l for l in labels if not passed[l]],all=all(passed[l] for l in labels))
    def compare(*ids):
        return [f'{panel}/R/'+ACTIONS[i] for panel in ('solo','pvp') for i in ids]
    sectors=dict(senses=bundle(compare(1,2)+['tracking/positive','tracking/live','tracking/zero']),
        spectrum=bundle(compare(10,11,12,7,18,21,22,26)),
        tissue=bundle(compare(3,4,5,16,6,17)),
        adaptation=bundle([q+'/'+k for q in ('solo','pvp') for k in ('net_late_minus_early','toxic_avoidance')]))
    slopes=bundle([f'{p}/capacity_{k}' for p in ('medium','high') for k in ('R','shells')]+['development/high_minus_sparse','development/high_minus_sparse_768'])
    adj={}
    for p in ('medium','high'):
        adj[p]={f'{a}_{b}':bundle([f'{p}/adjacent_{k}_{a}_to_{b}' for k in ('R','hard')])
                for a,b in zip(CAPS,CAPS[1:])}
    levels={p:[k for k,e in adj[p].items() if e['all']] for p in adj}
    sectors['scaling']=dict(slopes=slopes,joint_steps=levels,adjacent=adj,all_adjacent=all(len(a)==5 for a in levels.values()),
                        all=slopes['all'] and all(len(a)>=2 for a in levels.values()))
    v=dict(science_conjunction=all(o['all'] for o in sectors.values()),holm_hits=sum(passed.values()),family=len(rows),
           sectors=sectors)
    path=OUT/'graduation.json'
    if save:dump(path,v,True)
    assert json.loads(path.read_text())==v
    print('Science conjunction',v['science_conjunction'], v['holm_hits'],'/',len(rows))
    return v
if __name__=='__main__':verify('--write' in sys.argv)
