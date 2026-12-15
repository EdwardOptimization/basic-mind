"""Derived, descriptive only. No simulation, selection, or additional hypothesis tests."""
from protocol import *
from stats import csv_bytes
def ratio(a,b):
    return float(a/b) if b else None

def matched(data):
    out={}
    for pan in ('solo','pvp'):
        v=data[pan];a=v[0]
        same=a['births']==0
        singleton_count=int(sum(same))
        assert (v[6]['final'][same]==a['final'][same]).all()
        spans={}
        for i in range(len(ACTIONS)):
            row=v[i]; first=row['first_rupture']>0
            suffix=(row['steps']-row['first_steps'])
            early_adv=row['first_hard']*12000-row['first_acid']*12000
            late_adv=row['hard']*12000-row['acid']*12000-early_adv
            at_risk=suffix>0
            spans[ACTIONS[i]]=dict(
              preference_over_lifetime=[float(row['probe'+str(j)].mean()/16) for j in range(5)] if i in (0,7,10,11,12) else None,
              preference_at_end_alive=ratio(int(row['probe4'].sum()),16*row['alive'].sum()) if i in (0,7,10,11,12) else None,
              completed_net_gains=[ratio(np.dot(row['alive'],u),row['alive'].sum()) for u in (early_adv,late_adv)],
              completed_ruptures=[ratio(np.dot(row['alive'],u),row['alive'].sum()) for u in (row['first_acid'],row['acid']-row['first_acid'])],
              early_acid_lives_lost_by_mid=int(sum((row['first_acid']>0)&~at_risk)),
              early_acid_lives_reaching_late=int(sum((row['first_acid']>0)&at_risk)),
              in_late_panel_first_acid=int(row['first_acid'][at_risk].sum()),
              in_late_panel_late_acid=int((row['acid']-row['first_acid'])[at_risk].sum()),
              intact_prefix_192=int(row['timeline'][:,4,0].sum()),
              profitable_recovery=int(sum((row['hard_after_acid']>0)&(row['R']>0))),
              shells_after_rupture=int(row['hard_after_acid'].sum()),
              physically_identical=int(sum(a['physical']==row['physical'])),
              full_trajectory_identical=int(sum(a['final']==row['final'])),
              divided_lives=int(sum(row['births']>0)),reached_8=int(sum(row['peak']>=8)),
              any_complete_port_coverage=int(sum(row['coverage_ticks']>0)),full_light_coverage=int(sum(row['full_light_ticks']>0)),
              all_three_seen_ports=int(sum(row['three_colors']>0)),any_active_link=int(sum(row['signals']>0)),
              with_internal_after_fork=int(sum(row['suffix_signal']>0)),
              tasted_acid=int(sum(row['sour']>0)),ruptured=int(sum(first)),
              able_to_act_post_rupture=int(sum(row['life_after_acid']>0)),opened_post_rupture=int(sum(row['hard_after_acid']>0)),
              sweet_contact=int(sum(row['sweet']>0)),opens=int(row['hard'].sum()),ruptures=int(row['acid'].sum()),
              first_rupture_median=float(np.median(row['first_rupture'][first])) if first.any() else None,
              signed_shortfall_or_gain=float(np.mean(row['energy']-41000)),
              highest_energy=int(row['energy'].max()),positive_lives=int(sum(row['R']>0)),
              shell_counts_of_profitable_lives=np.bincount(row['hard'][row['R']>0]).tolist(),
              active_ticks_early=int(row['first_steps'].sum()),active_ticks_late=int(suffix.sum()),
              reaches_late=int(sum(suffix>0)),completes=int(sum(row['alive'])),
              energy_per_exposed_tick=[ratio(early_adv.sum(),row['first_steps'].sum()),ratio(late_adv.sum(),suffix.sum())],
              acid_per_exposed_tick=[ratio(row['first_acid'].sum(),row['first_steps'].sum()),ratio((row['acid']-row['first_acid']).sum(),suffix.sum())],
              terminal_energy_delta_vs_B=float(np.mean(row['energy']-a['energy'])))
        out[pan]=dict(singleton_no_diff_equal=singleton_count,details=spans)
    return out

def audit(write=False):
    data=split(np.fromfile(OUT/'ledger.bin',REPORT))
    m=matched(data)
    rates=[]
    for label,v in data.items():
        if label=='orbit':continue
        rows=[0] if label in ('solo','pvp') else range(6)
        for j in rows:
            x=v[j]
            a=x['cells'].sum(0)
            bins=np.arange(1,len(a)); tau=np.log(.5)/np.log1p(-bins/len(a))
            rates.append(dict(panel=label,cap=(32 if len(rows)==1 else CAPS[j]),
               late_units=int(a[1:].sum()),fast_lt_2=int(a[1:][tau<2].sum()),
               slow_gt_100=int(a[1:][tau>100].sum()),slow_gt_300=int(a[1:][tau>300].sum()),
               mature_ticks=int(x['mature_ticks'].sum()),coincident=int(x['coexist_ticks'].sum()),
               full_socket=int(sum(x['coverage_ticks']>0)),full_spectrum=int(sum(x['full_light_ticks']>0)),
               three_colors=int(sum(x['three_colors']>0)),live_count=int(sum(x['alive']>0))))
    for fname,body in [('mechanism.json',(json.dumps(m,allow_nan=False,indent=2,sort_keys=True)+'\n').encode()),('spectrum.csv',csv_bytes(rates))]:
        p=OUT/fname
        if write:
            with p.open('xb') as f:f.write(body)
        assert p.read_bytes()==body
    return m
if __name__=='__main__':audit('--write' in sys.argv)
