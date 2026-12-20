from analysis import tests
from run_l1b import *
gate=json.load(open('results/base_gate.json'))
assert gate['base_pass'] and not Path('frozen.json').exists()
rows=sum([json.load(open('results/'+p+'.json')) for p in ['second_sweep','calibration']],[])
cfg={}
for a in ARMS[:3]:
    choices=[]
    for lr in sorted({r['cfg']['lr'] for r in rows if r['arm']==a}):
        pair=[r for r in rows if r['arm']==a and r['cfg']['lr']==lr]
        if len(pair)!=2:continue
        if not all(r['peak']<26 and r['segments'][0]['updates']==0 and r['segments'][2]['updates']>0 and (a==ARMS[2] or (r['probe_equal'] and r['segments'][2]['recruit']==1 and r['snap'] is not None and r['snap']<200)) for r in pair):continue
        choices.append((np.mean([r['segments'][3]['speed'] for r in pair]),lr))
    print(a,choices)
    speed,lr=max(choices)
    cfg[a]=dict(lr=lr,threshold=1.6,interval=8,capacity=1024)
gate['online_dev']=[r for r in rows if r['cfg']==cfg[r['arm']]]
json.dump(gate,open('results/base_gate.json','w'),indent=2)
doc="""# L1b 正式封存

正式种子 101–110，每种子五臂全部保留。全程 50 Hz，阶段边界为 30、60、240、270 秒，伤后晚段从 180 秒起，恢复首段为 5 秒。直立按 Rzz ≥ 0.8，速度为每步目标距离减少量除以 20 ms，单位 mm/s。捕获统计窗口内总数。噪声稳定性用该段平均闭合速度。匹配探针重置独立物理副本，固定初态、随机流与健康策略槽，前后各 30 秒，单体使用当时权重。切回延迟按恢复后首次选择槽 0 计，并同时报告切换前槽及失败。健康策略不更新，只有预测偏差触发学习，阈值与学习率见 frozen.json。开发集按满足物理、睡眠、更新与分槽隔离条件后的晚段均速选学习率。

主比较均为 LivingMind 减下列对手。按种子配对，双侧 t 检验与非零差值绝对值平均秩的精确全符号枚举各在全部 12 项内做 Holm 校正。两者均小于 0.05 且方向为正才算胜出。另报未校正 95% t 区间。全零差值两项 p=1。C0 要求健康均速至少 120、直立率至少 95%、各次反射 p99 小于 1 ms、更新占比低于 5%。C1 要求四项晚段对 RMA 和被动均胜。C2 要求噪声误招募至多 1 次、干净招募至少 8 次、切回小于 200 ms，并报告单体对比和匹配探针。C3 如实报告与分槽 Adam 的三项比较。

"""
Path('LOCK.md').write_text(doc+'\n'.join(f'{i}. {a} {k}' for i,(a,k) in enumerate(tests,1))+'\n')
paths=[*Path('.').glob('*.py'),*map(Path,['raw/innate_base.pt','raw/static_rma.pt','raw/warm.pt','results/base_gate.json','LOCK.md','../../self_practicing_mind/g2_meta_local_dna/dna.py','../../self_practicing_mind/g2_meta_local_dna/raw/evolved_dna.pt'])]
json.dump(dict(gate=True,configs=cfg,tests=tests,hashes={str(p):sha(p) for p in paths}),open('frozen.json','x'),indent=2)
