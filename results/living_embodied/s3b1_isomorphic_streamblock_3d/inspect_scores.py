from analysis import *
data=read()
for body in all_bodies:
 for arm in range(3):
    a=data[body,'N64'][3*arm:3*arm+3]
    m=a.mean((0,1))
    print(body,'ABC'[arm],'walk, k, strict, silent, go, ood, rate, R2, gap, U', ' '.join(f'{x:.5g}' for x in [*m[[20,0,6,1,21,3,2,9]],m[12]-m[11],m[4]]))
    print('width32,128,long, max',*[data[body,k][3*arm:3*arm+3,:,0].mean() for k in ['N32','N128','long']],a[:,:,7].max())
 print('causal:',[data[body,k][:3,:,0].mean() for k in controls])
 print('scale max',np.max(abs(data[body,'DoubleScale']-data[body,'N64'][:3])))
 print('A directional means',data[body,'N64'][:3,:,14:20].mean((0,1)))
rows=list(csv.DictReader(open('results/paired_holm.csv')))
print('rejections',sum(int(r['reject']) for r in rows))
print([(r['body'],r['contrast'],r['metric'],float(r['mean_diff']),float(r['holm'])) for r in rows if r['reject']=='1' and ('K' in r['metric'] or r['contrast']=='A')])
