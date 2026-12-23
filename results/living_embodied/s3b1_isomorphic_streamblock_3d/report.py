from analysis import *
data=read()
def fmt(x):return f'{x:.4g}'
def tab(header,rows):
 return '| '+' | '.join(header)+' |\n|'+'---|'*len(header)+'\n'+''.join('| '+' | '.join(fmt(x) if not isinstance(x,str) else x for x in row)+' |\n' for row in rows)+'\n'
primary=[]; coding=[];width=[];causal=[];axes=[];morph=[];cell=[]
for b in all_bodies:
 for i,arm in enumerate('ABC'):
    def batch(k):return data[b,k][3*i:3*i+3]
    a=batch('N64')
    m=a.mean((0,1))
    primary.append([b,arm,m[20],m[22],m[0],batch('long')[:,:,0].mean(),m[5],m[6],m[1],a[:,:,7].max(),m[4]])
    coding.append([b,arm,m[21],m[3],m[21]/(m[3]+1e-12),m[2],m[9],m[10],m[11],m[12],m[12]-m[11]])
    width.append([b,arm,*[batch(c)[:,:,0].mean() for c in cases[:3]]])
    r=[list(map(float,list(t.values())[2:])) for t in csv.DictReader(open('results/walk_axes.csv')) if t['body']==b and t['champion'][0]==arm]
    axes.append([b,arm,*np.mean(r,0)])
    if not i:causal.append([b,m[0],*[batch(c)[:,:,0].mean() for c in controls]])
for row in csv.DictReader(open('results/morphogen.csv')):
 if row['name'].startswith('A'):
    morph.append([row['name'],row['endpoint'],*[float(row[k]) for k in ['min','max','ratio_1overAlpha','g_shunt','mean_abs_pred_out','mean_abs_pred_crit','mean_abs_out_crit']]])
for row in csv.DictReader(open('results/synapse.csv')):
 if row['name'].startswith('A') and float(row['normalized_pre'])==.25 and float(row['pred'])==0 and float(row['post'])!=0:
    cell.append([row['name'],*[float(x) for x in list(row.values())[2:]]])
out='''# S3-B1 | Spinal movement survived selection. Delayed recall failed.

The frozen Isomorphic champions moved in the requested direction when the spinal cord received a direct intent. They produced essentially no control after a neutral Go pulse. FlatTau behaved similarly. Ungated System-1 moved during both silence and Go. All three arms scored zero strict passes and zero credited unseen-cue silence at width 64.

![Six-panel blind comparison](figures/s3b1.png)

## Native blind examination

Each body and arm averages three champions on 32 paired life seeds. Maxima are over all included lives. K combines two signed linear velocity components with signed yaw rate. A denotes Isomorphic, B FlatTau and C System-1. The replay score uses noise-free spinal drive during binding. Tail uses the last two seconds of each noisy A1 bout.

'''
out+=tab(['Body','Arm','Replay K','Tail K','K 2.5 s','K 4.5 s','Cosine','Strict','Quiet RMS','Quiet max','U'],primary)
out+='''The positive replay score survived transfer to Hex12. A descriptive breakdown on the same verified trajectories shows positive translation as well as turning. Yaw contributes the largest numerical term. These metrics alone do not demonstrate sustained gait. The noisy tail can even be negative on Crawler6.

'''
out+=tab(['Body','Arm','X (m/s)','Y (m/s)','Yaw (rad/s)','Replay K'],axes)
out+='''## Prediction and selectivity

The table divides the two mean RMS values with a 1e-12 denominator offset. Per-life ratios are in raw records. Near zero, a ratio close to one is uninformative. The locked silence criterion also requires familiar Go RMS at least .10 and at least twice unseen RMS. Prediction R² uses uncentered energy across the entire sensory bus. A negative value means larger squared error than outputting zeros.

'''
out+=tab(['Body','Arm','Go','Unseen','Ratio','Credit','R² fam','R² unseen','Err fam','Err unseen','Gap'],coding)
out+='''Gate 0 established that sampled genomes could pass both thresholds. The evolutionary objective did not require preserving reconstruction. In particular A101 had much larger prediction errors than the other two A champions. A positive surprise gap in some arms did not produce selective control.

## Width and causal controls

'''
out+=tab(['Body','Arm','K at 32','K at 64','K at 128'],width)
out+=tab(['Body','Intact A','NoPlastic','WrongCue','DoubleScale'],causal)
out+='''The same 616 bytes were used at all widths. NoPlastic disabled both learning and exploration. WrongCue shifted the six exam cues by two while leaving the scoring axes fixed. DoubleScale reproduced intact A metrics and trajectory digests exactly. With near-zero intact K the ablations cannot demonstrate successful memory.

## Morphogen audit

Slow denotes the endpoint with smaller leak. Ratio is max alpha divided by min alpha. The last three columns are mean absolute differences over 64 positions for predictive, motor and critic envelopes. Opposite endpoint polarities and large variation in leak ranges preclude a consistent polarity claim.

'''
out+=tab(['Champion','Endpoint','Min','Max','Ratio','Shunt','Pred–out','Pred–crit','Out–crit'],morph)
out+='''Effective synaptic responses below use pre=.25, prediction=0 and weight=0. The rate-scaled cell outputs precede the activity-dependent inverse norm. The full probes, spatial curves and discrete time constants are in [synapse.csv](results/synapse.csv), [spatial.csv](results/spatial.csv) and [morphogen.csv](results/morphogen.csv).

'''
out+=tab(['Champion','Target','Prediction','Pred step','Command step'],cell)
out+='''## Statistical and scientific interpretation

Of [192 paired exact tests](results/paired_holm.csv), 48 survived global Holm correction. The comparisons use 32 life draws conditional on these nine champions. They do not establish generality across evolutionary seeds. On every body A replay exceeded .05 and familiar R² fell below .30 after correction. A delayed K versus zero and intact versus WrongCue both had adjusted p=1 on all three bodies. No corrected K test supported delayed recall, width improvement or transfer of delayed recall.

The fitness equation explains how a controller can score positively with no delayed response. At K_delay=0, a replay score of .13 and U=1 still earn .0195. A negative delay score reduces that value. Silence and novelty affect only the positive delay term. This provides an incentive compatible with the observed inactivity. These data cannot identify the gate, command binding or cortical state as the sole cause.

## Protocol and reproducibility

The [initial lock](LOCK.initial.md) contains Gate 0, timing, scoring and inference decisions. The [priors ledger](PRIORS_LEDGER.md) records the inherited cell and the pre-lock recurrence adjustment. The RTX 5080 ran 192 candidates across four worlds per training body per generation. Training accounting including the retry allowance was 3983.76 seconds (66.4 minutes).

The first launch stopped at C202 generation 3 on one Warp iteration warning. The original seven completed runs were retained. C202 restarted from its original seed. Both remaining runs finished at the original 12 iterations with no fallback. The first two scores differed across launches. GPU physics is therefore not claimed to replay bitwise. See [retry policy](RETRY.md), [first log](results/first_attempt.log) and [restart log](results/retry.log).

The [nine frozen champions](LOCK.md) passed post-freeze parity on both locked 500-tick histories, worst absolute error 4.96e-6. Hex12 was opened only after clearance. The C++17 verifier replays 864 selection and 4320 blind trajectories. Digests include substep positions and velocities, tick controls, cortical activation, surprise and gate outputs. It also reconstructs all 540 optimizer updates from the recorded fitness inputs and independently checks paired differences and exact Wilcoxon–Holm calculations. Full per-champion measurements are in [summary.csv](results/summary.csv). To verify from this directory run

```bash
source env.sh
"$PY" verify.py
sha256sum -c checksums.sha256
```
'''
Path('REPORT.md').write_text(out)
