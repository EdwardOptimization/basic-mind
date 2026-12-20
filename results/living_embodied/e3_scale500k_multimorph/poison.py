from harness import *
d=np.load('raw/evo_dna_500k.npz')['dna']
a,t=sim.run(d,seeds,trace=True)
count=ct.CDLL(None).injection_count()
ids=np.load('raw/dev0.npz')['ids']
assert count==132000 and (a[0,:,11]>1e9).all()
assert list(ids)==[trace_id(z) for z in t[0]]
result=dict(frames=count,changed=0,min_sentinel=a[0,:,11].min())
if os.getenv('E3_VERIFY')=='1':assert json.loads(Path('raw/poison.json').read_text())==result
else:save('raw/poison.json',result)
