"""Read-only descriptive diagnostics. No fitting, no rescoring, no new test seeds."""
from protocol import OUT,SEL,REPORT,split
from stats import csv_bytes
import json,sys
import numpy as np

def div(a,b):
    return float(a)/float(b) if b else None

def audit(write=False):
    data=split(np.memmap(OUT/'ledger.bin',REPORT,'r'))
    f=json.loads((OUT/'fixtures.json').read_text())
    scans=[dict(mode=int(k),arena=tag,index=i,**a)
           for k,v in f['modes'].items()
           for tag,s in v['SingleConeContactScan'].items() for i,a in enumerate(s)]
    assert len(scans)==64 and max(x['R'] for x in scans)<850
    g=np.fromfile(SEL/'DNA_B.bin','i1').astype(int)
    start=44+int(g[0]/2)
    # At equal range ignoring shot noise: intensity ambiguity does NOT imply
    # absence of statistical information. Include the best ideal scalar split.
    lo=np.arange(64,257)*4
    hi=np.arange(64,257)*11
    t=np.arange(0,hi.max()+2)
    sensitivity=(hi[:,None]>=t).mean(0)
    specificity=(lo[:,None]<t).mean(0)
    balance=.5*(sensitivity+specificity)
    info=dict(ideal_peak=[int(hi.min()),int(hi.max())],ideal_flank=[int(lo.min()),int(lo.max())],
              collisions=np.intersect1d(lo,hi).tolist(),ideal_best_balanced_accuracy=float(balance.max()),
              oracle_cp_max=float(max(z['R'] for z in scans)),resting_gain=start,g14=int(g[14]),g8=int(g[8]),
              micro=f['micro']['panels'],split_cost=240,recovered_per_nonterminal_cell=120)
    assert info['collisions'] and lo.max()>hi.min()
    for panel in ('solo','pvp'):
        z=data[panel][0];q=z['R']>0
        def total(key):return int(z[key].sum())
        def per(a,b):return div(total(a),total(b))
        assert total('light_low')+total('light_middle')+total('light_high')==total('warning_action')
        assert (z['sour_flips']<=z['sour_signs']).all()
        assert (z['internal_plastic']<=z['internal_links']).all()
        assert (z['reclaimed']<=z['deaths']).all()
        assert (z['aff_plastic']<=z['aff_links']).all()
        info[panel]=dict(calcium_enhanced_cell_ticks=total('ca_delivered'),
                         calcium_motor_ticks=total('ca_motor'),calcium_lift=total('ca_delta'),
                         calcium_fraction=per('ca_delivered','cell_ticks'),calcium_endplate_fraction=per('ca_motor','steps'),
                         isolated_birth_enhanced=int(data[panel][16]['ca_delivered'].sum()),
                         isolated_after_192_enhanced=int(data[panel][5]['ca_suffix'].sum()),
                         profitable=int(q.sum()),profitable_wo_triple=int((q&(z['three_colors']==0)).sum()),
                         profitable_wo_connected_triple=int((q&(z['graph_three']==0)).sum()),
                         profitable_born_without_peak=int((q&(z['initial_sheet']//4!=z['hotwire'])).sum()),
                         alive35=int(sum(z['steps']>35)),N35=float(z['early_35_N'].mean()),
                         tricone35=float(z['early_35_triple'].mean()),
                         earned_after_rupture=int(sum(q&(z['hard_after_acid']>0))),
                         stable_samples=total('stable_samples'),internal_eligible=total('internal_eligible'),
                         internal_edges=total('internal_links'),internal_dw=total('internal_plastic'),
                         internal_dmu=total('internal_mu_change'),
                         births_with_internal_dw=int((z['internal_plastic']>0).sum()),
                         births_with_interior_trace=int((z['internal_eligible']>0).sum()),
                         output_eligible=total('output_eligible'),output_dw=total('output_plastic'),
                         aff_dw=total('aff_plastic'),internal_dw_rate=per('internal_plastic','internal_links'),
                         ac_occupied=per('internal_eligible','internal_links'),
                         flips=total('sour_flips'),positive_before=total('sour_signs'),
                         reversal_in=total('warning_in'),reversal=total('warning_reversed'),
                         without_acid=total('sour_reversal_without'),new_retreat=total('sour_changed_outward'),
                         by_lum={k:dict(count=total(k),out=total(k+'_out'),rate=per(k+'_out',k))
                                 for k in ('light_low','light_middle','light_high')},
                         uptake_after_contact=per('hard_after_acid','hard'),
                         reclaimed=float(120*z['reclaimed'].mean()),
                         profit_not_from_shell=int((q&(z['hard']==0)).sum()))
    for name,a in [('sparse',data['sparse'][5]),('high',data['high'][5])]:
        info[name]=dict(mean_refund=120*float(a['reclaimed'].mean()),mean_deaths=float(a['deaths'].mean()),
                        early35_N=float(a['early_35_N'].mean()),live_N=float((a['cell_ticks']/a['steps']).mean()),
                        all_N=float(a['cell_ticks'].mean()/768),survival=float(a['alive'].mean()),
                        mean_last_alive_N=div(int(a['terminal_cells'].sum()),int(a['alive'].sum())))
    for file,b in [('substrate.json',(json.dumps(info,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()),
                   ('single_cone_scan.csv',csv_bytes(scans))]:
        path=OUT/file
        if write:
            with path.open('xb') as stream:stream.write(b)
        assert b==path.read_bytes()
    print('Contact scan, photometric ambiguity, reflux and signed updates verified')
if __name__=='__main__':audit('--write' in sys.argv)
