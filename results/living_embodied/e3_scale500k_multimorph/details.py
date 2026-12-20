from stats import *
def details():
 data=[dict(np.load(f'raw/dev{i}.npz')) for i in range(5)]
 d=data[0];m=d['metrics']
 return dict(training_ranking=diagnostic(),solver_limit_messages=Path('results/gpu.log').read_text().count('solver iterations limit reached'),
   line_search_limit_messages=Path('results/gpu.log').read_text().count('linesearch iterations limit reached'),
   max_replay_error=np.vstack([r[k] for r in data for k in ['replay','shadow']])[:,:4].max(0).tolist(),
   raw_late_mean=m[:,8].mean(),raw_hand_gain=m[:,6].mean()-data[4]['metrics'][:,6].mean(),
   development=[dict(seed=s,explore_last30=1000*v[12000:13500].mean(),pure_raw=row[6],pure_active=row[16],
     pure_caps=row[7],fall_time_s=None if up.all() else np.flatnonzero(~up)[0]/50+.02) for s,row,v,up in zip(seeds,m,d['velocity'],d['upright'])])
if __name__=='__main__':save('results/diagnostics.json',details())
