from run_l1d import *
gate='results/injury_gate.json'
dev=json.load(open(gate))
assert all(f['injury']<=min(80,.2*f['healthy']) and f['up']>.95 and a['late']>max(f['late'],e['late'])+20 for f,a,e in zip(dev['rows'][:2],dev['rows'][2:4],dev['rows'][4:6]))
assert sha(W)=='d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d' and sha(G)=='f21c8fa15d1de9545ff7f48c3431b3d1c46f22091390d07a1183a00c96620e96'
files=[W,G,B,'LOCK.md',gate,'results/breeding_curve.csv',str(Path(G).parent.parent/'dna.py'),'../l1b_living_quadruped/quad_env.py']+[s+'.py' for s in 'dev screen quad_env postnatal_dna replay breed_stream_dna run_l1d seal'.split()]
json.dump(dict(sealed_ns=time.time_ns(),seeds=list(range(101,111)),arms=arms,lr=dev['chosen'],dead=[1,3],gear=0,damping=10,criteria=Path('LOCK.md').read_text(),hashes={f:sha(f) for f in files}),open('frozen.json','x'),indent=2)
