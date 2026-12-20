import sim6,sim8,numpy as np,json
data={}
for m in [sim6,sim8]:
 d=m.decode(np.zeros(52))
 for t in [True,False]:
  a=m.run(d,range(1,17),mode=2,training=t)[0]
  print(m.N,t,a[:,0].min(),a[:,12].min(),a[:,21],flush=True)
  data[f'{m.N}_{t}']=a.tolist()
open('raw/baseline.json','w').write(json.dumps(data))
