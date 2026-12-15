"""Descriptive decompositions only. No selection, seed choice or hypothesis edits."""
from protocol import OUT,BASE,authorized
from stats import *
import hashlib,math

def metrics(z):
    n=z['peak']
    k=z['edges_at_peak']+z['receptor_count']+z['muscles_at_peak']
    # Conservative dynamic state count. Exclude all static index bits, masks, RNG,
    # counters, allocation holes, constant offsets and the frozen DNA itself.
    dynamic=16*n+5*k+7
    packed=2*(16*n+5*k)+4*2+3*4
    assert np.array_equal(z['bytes_live'],88+48*n+12*k)
    assert np.array_equal(z['scalars_live'],20+24*n+6*k)
    return dynamic,packed

def brief(z):
    dyn,weight=metrics(z)
    def avg(x):return float(x.mean()) if len(x) else None
    return dict(worlds=len(z),mean_N_peak=avg(z['peak']),peak_fibres=avg(z['receptor_count']),
        motor_units=avg(z['muscles_at_peak']),inner_bundles=avg(z['edges_at_peak']),
        occupied_bytes_over_genome=avg(z['bytes_live']/80),occupied_words_over_genes=avg(z['scalars_live']/80),
        dynamic_bytes_over_genome=avg(weight/80),dynamic_scalars_over_genes=avg(dyn/80),
        dynamic_ge50=int((dyn>=4000).sum()),occupied_gt100=int((z['bytes_live']>8000).sum()),
        dynamic_ge100=int((dyn>=8000).sum()),all_six=int((z['path_bands']==6).sum()),
        paths_2_or_more=int((z['max_hops']>=2).sum()),mixed_rates=int((z['fast_slow']>0).sum()),
        fast_sampled=int(z['fast_ticks'].sum()),slow_sampled=int(z['slow_ticks'].sum()),
        sampled=int(z['gate_cells'].sum()))
def descriptive(y,dnas,plans):
    size=[];complexity=[];epochs=[]
    for tag in ('B','A'):
        for m in range(5):
            v=y[tag][m]
            z=v[-1]
            for floor in (1,128):
                u=z[z['peak']>=floor]
                size.append(dict(arm=tag,mode=m,min_peak=floor,**brief(u)))
            for j,k in enumerate(CAPS):
                hit=v[j]
                complexity.append(dict(arm=tag,mode=m,cap=k,replicates=len(hit),
                        hit_cap=int((hit['peak']==k).sum()),winners=int((hit['R']>0).sum()),
                        survivors=int(hit['alive'].sum()),live_average_n=float(hit['cell_ticks'].sum()/hit['steps'].sum()),
                        sensory_160=int((hit['receptor_count']==160).sum()),
                        beyond_afferent_count=int((hit['peak']>160).sum()),
                        mean_t_peak=float(hit['age_to_growth'].mean()),
                        mean_terminal_n=float(hit['terminal_n'].mean()),mean_mitosis=float(hit['births'].mean()),
                        mean_removed=float(hit['deaths'].mean()),mean_pruned=float(hit['pruned'].mean()),
                        mean_rent=float(hit['rent'].mean()),mean_energy=float(hit['energy'].mean()),
                        mean_trauma=float(hit['hurt'].mean()),mean_organics=float(hit['hard'].mean()),
                        mean_corrosion=float(hit['acid'].mean()),mean_steps=float(hit['steps'].mean()),
                        mean_R=float(hit['R'].mean())))
    for panel in ('solo','pvp'):
        b=pooled(y,panel)
        for m in (3,4):
            for risk in ('all','survivors'):
                v=b[b['history']==m];v=v if risk=='all' else v[v['alive']==1]
                row=dict(panel=panel,mode=m,population=risk,n=len(v))
                for j in ['hard','sour','acid','fast','taste','hurt','cracks','steps']:
                    row[j+'_first']=int(v['first_'+j].sum())
                    row[j+'_late']=int(v[j].sum()-v['first_'+j].sum())
                row['n_first']=float(sum(v['epoch'+(str(i) if i else '')] for i in range(4)).mean()/384) if len(v) else None
                row['n_late']=float(sum(v['epoch'+str(i)] for i in range(4,8)).mean()/384) if len(v) else None
                epochs.append(row)
    b,a=matchup(dnas,plans,y)
    D=plans['duel']
    assert (D['mode'][0]==D['mode'][1]).all()
    contest=[]
    for m in (3,4):
        mask=(D['mode'][0]==m)
        x=b[mask]-a[mask]
        contest.append(dict(mode=m,pairs=len(x),wins_B=int(sum(x>0)),ties=int(sum(x==0)),wins_A=int(sum(x<0)),
                     mean_B=float(b[mask].mean()),mean_A=float(a[mask].mean()),mean_delta=float(x.mean())))
    # Show where the additional capacity actually improved the two outcomes together.
    transitions=[]
    for tag in ('B','A'):
        for m in range(5):
            panel=y[tag][m]
            for j,n in enumerate(CAPS[1:]):
                l,r=panel[j],panel[j+1]
                transitions.append(dict(arm=tag,mode=m,start=CAPS[j],stop=n,worlds=len(l),
                    byte_identical=int(sum(i.tobytes()==k.tobytes() for i,k in zip(l,r))),
                    delta_R=float((r['R']-l['R']).mean()),delta_hard=float((r['hard']-l['hard']).mean()),
                    delta_mortality=float((l['alive']-r['alive']).mean()),
                    delta_rent=float((r['rent']-l['rent']).mean()),
                    both_up=int(((r['hard']>l['hard'])&(r['R']>l['R'])).sum())))
    return {k+'.csv':csvtext(t) for k,t in [('footprint',size),('tissue_detail',complexity),('exposure',epochs),
         ('arena_detail',contest),('adjacent_descriptive',transitions)]}
def generate():
    dnas=authorized();plans=layout(dnas,BASE);y=load((OUT/'worlds.i64').read_bytes(),plans)
    for name,body in descriptive(y,dnas,plans).items():
        with (OUT/'score'/name).open('x') as f:f.write(body)
if __name__=='__main__':generate()
