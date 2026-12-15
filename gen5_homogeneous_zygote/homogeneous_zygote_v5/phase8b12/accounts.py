"""Compact reporting tables. No optimization, new worlds or extra tests."""
from stats import OUT, SEL, np, json, REPORT, split, csv_bytes, CAPS, ACTIONS
from pedigree import read_files, STATS, WORLDS
import sys


def tables():
    results = json.loads((OUT/'summary.json').read_text())
    fixtures = json.loads((OUT/'fixtures.json').read_text())
    files = {'blind_scan.csv':csv_bytes([dict(mode=k,**r) for k,v in fixtures['modes'].items() for r in v['scan']])}
    gen, islands, times, scaling = [], [], [], []
    pops,_ = read_files()
    summed = np.stack([x['totals'] for x in pops])
    for j,label in enumerate(('Natural-B','Unicell-Evo')):
        for g in range(summed.shape[1]):
            v = summed[:,g,j]
            means = v.mean((0,1))/WORLDS
            gen.append(dict(arm=label,generation=g,active_rows_per_island=(v[:,:,0]>0).sum(1).mean(),
                            top_mean_R=v[:,:,0].max(axis=1).mean()/WORLDS,
                            zero_islands=int((v[:,:,0].max(axis=1)==0).sum()), **dict(zip(STATS,means))))
        for i,pop in enumerate(pops):
            rows = pop['totals'][-1,j]
            top=rows[rows[:,0].argmax()]
            finalists = json.loads((SEL/'GENOMES.json').read_text())['runoff_ledger'][j][4*i:4*i+4]
            r = np.asarray(finalists,dtype='i8')
            islands.append(dict(arm=label,site=i,train_max_R=top[0]/WORLDS,train_mean_R=rows[:,0].mean()/WORLDS,
                         runoff_max_R=r[:,0].max()/512,finalist_mean_R=r[:,0].mean()/512,
                         finalist_mean_N=r[:,6].mean()/512,finalist_mean_internal=r[:,7].mean()/512,
                         finalist_shells=r[:,3].sum(),finalist_ruptures=r[:,8].sum()))
    files['generations.csv']=csv_bytes(gen)
    files['islands.csv']=csv_bytes(islands)
    records = split(np.fromfile(OUT/'ledger.bin',REPORT))
    for label in ('low','medium','high','sparse','solo','pvp'):
        for tier in (CAPS if label in ('low','medium','high','sparse') else [32]):
            name = 'Natural-B' if label in ('solo','pvp') else str(tier)
            v=results[label][name]
            for line in v['timeline']:
                times.append(dict(panel=label,cap=tier,**line))
            scaling.append(dict(panel=label,cap=tier,n=v['n'],R=v['R'],survival=v['alive'],positive=v['r_positive'],
                        active_cells=v['mean_cells'],active_external=v['external'],active_internal=v['mean_links'],
                        mean_N_last=v['count'],mean_N_survivors=v['timeline'][-1]['cells'],
                        mature_cell_p10=v['tau_cell'].get('p10_p50_p90',[None]*3)[0], mature_cell_p50=v['tau_cell'].get('p10_p50_p90',[None]*3)[1],
                        mature_cell_p90=v['tau_cell'].get('p10_p50_p90',[None]*3)[2],entropy=v['entropy_bits'],
                        coexistence=v['coexist_ticks']/v['mature_ticks'] if v['mature_ticks'] else None,byte_ratio=v['bytes_ratio'],
                        scalar_ratio=v['scalar_ratio'],rent=v['rent'],soft=v['soft'],hard=v['hard'],acid=v['acid']))
    files['growth.csv']=csv_bytes(times)
    files['capacity.csv']=csv_bytes(scaling)
    anatomy={}
    for k in ('solo','pvp'):
        a=records[k][0]
        by_color=[]
        for hard,toxic in ((i,j) for i in range(3) for j in range(3) if i!=j):
            q=a[(a['hotwire']==hard)&((3-a['hotwire']-a['tint'])==toxic)]
            by_color.append(dict(shell=hard,acid=toxic,n=len(q),opened=int(q['hard'].sum()),
                                 ruptures=int(q['acid'].sum()),mean_R=float(q['R'].mean())))
        assert sum(r['n'] for r in by_color)==len(a)
        assert np.all(a['body_bytes']==64+48*a['count']+12*(a['external_end']//4+a['links']))
        assert np.all(a['scalar_count']==18+24*a['count']+6*(a['external_end']//4+a['links']))
        positive=a[a['R']>0]
        part=dict(positive=len(positive),profitable_no_shell=int(sum(positive['hard']==0)),
                  profitable_no_soft=int(sum(positive['soft']==0)), R_from_lives_opening_no_shell=float(
                      positive[positive['hard']==0]['R'].sum()/positive['R'].sum()) if len(positive) else None,
                  active_steps_per_half=[int(a['first_steps'].sum()),int((a['steps']-a['first_steps']).sum())],
                  phase_total={f:[int(a['first_'+f].sum()),int((a[f]-a['first_'+f]).sum())]
                               for f in ['soft','hard','sour','sweet','acid','burst']},
                  born=int(a['births'].sum()),dead_cells=int(a['deaths'].sum()),synthesized_internal=int(a['formed'].sum()),
                  mature_steps=int(a['mature_ticks'].sum()),coexist=int(a['coexist_ticks'].sum()),colors=by_color)
        anatomy[k]=part
    files['pathways.json']=(json.dumps(anatomy,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    def lineage(panel):
        r=summed[:,:,panel,: ,0]; all_z=np.max(r,axis=2)==0
        lengths=[]
        for row in ~all_z:
            run=0
            for live in row:
                run=run+1 if live else 0
                lengths.append(run)
        return dict(nonzero_island_generations=int(np.sum(~all_z)),total_island_generations=int(all_z.size),
                 effective_transitions=int((~all_z[:,:-1]).sum()),redraws=int(all_z[:,:-1].sum()),
                 longest_positive_run=max(lengths),positive_rows=int((r>0).sum()),max_sum_R=int(r.max()),
                 nonzero_generations=np.argwhere(~all_z).tolist(),cumulative_R=int(r.sum()),
                 birth_count=int(r.size*WORLDS),shell_count=int(summed[:,:,panel,:,3].sum()),
                 acid_count=int(summed[:,:,panel,:,8].sum()),soft_count=int(summed[:,:,panel,:,2].sum()),
                 mitoses=int(summed[:,:,panel,:,4].sum()),sum_final_cells=int(summed[:,:,panel,:,6].sum()),
                 sum_final_edges=int(summed[:,:,panel,:,7].sum()))
    hist={a:lineage(j) for j,a in enumerate(('Natural-B','Unicell-Evo'))}
    hist['matching_population_batches']=int(sum((x['pop'][:,0]==x['pop'][:,1]).all(axis=(1,2)).sum() for x in pops))
    hist['same_representative']=(SEL/'DNA_B.bin').read_bytes()==(SEL/'DNA_Unicell.bin').read_bytes()
    files['selection_pressure.json']=(json.dumps(hist,sort_keys=True,indent=2)+'\n').encode()
    return files


def audit_accounts(save=False):
    for name,b in tables().items():
        p=OUT/name
        if save:
            with p.open('xb') as f:f.write(b)
        assert p.read_bytes()==b,name




def audit_pressure(save=False):
    # Summaries of the original integer ledgers only. No population replay.
    pops,_=read_files()
    table=[]
    for i,arm in enumerate(('Natural-B','Unicell-Evo')):
        all_rows=np.stack([p['totals'][:,i] for p in pops])
        for a,b in ((0,16),(16,64),(64,192),(192,256)):
            g=all_rows[:,a:b]
            ix=(-g[:,:,:,0]).argsort(axis=2,kind='stable')[:,:,:32,None]
            for name,u in [('population',g),('first_32',np.take_along_axis(g,ix,axis=2))]:
                m=u.mean(axis=(0,1,2))/WORLDS
                table.append(dict(arm=arm,first=a,last=b-1,scope=name,
                    row_has_shell=np.mean(u[:,:,:,3]>0),
                    shell_count_over_soft_count=m[3]/m[2] if m[2] else None,**dict(zip(STATS,m))))
    p=OUT/'pressure.csv'
    b=csv_bytes(table)
    if save:
        with p.open('xb') as f:f.write(b)
    assert p.read_bytes()==b


if __name__=='__main__':
    audit_accounts('--write' in sys.argv)
    audit_pressure('--write' in sys.argv)
