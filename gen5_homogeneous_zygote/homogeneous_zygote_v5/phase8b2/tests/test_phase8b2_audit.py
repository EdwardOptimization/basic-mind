"""Independent consistency checks, frozen artifacts only. python3 -B ... -v"""
import sys, unittest, hashlib, json, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import *
from stats import comparisons,material
from pedigree import POP,GENS,SITES,WORLDS,equal,ancestry
from fixtures import check
def load(name):
    return json.loads((OUT/name).read_text())

class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=np.memmap(OUT/'ledger.bin',dtype=REPORT,mode='r')
        cls.tables=split(cls.raw)
    def test01_ledger_and_mortality(self):
        a=self.raw
        assert len(a)==29184 and a['steps'].min()>0 and a['steps'].max()==768
        assert not np.any((a['steps']<768)&(a['R']>0))
        x=56400+4250*a['soft']+55250*a['hard']-8500*a['acid']-a['motor']-a['hurt']-a['rent']-84*a['steps']
        assert np.array_equal(a['energy'],np.maximum(x,0))
        assert np.array_equal(a['R'],np.maximum(x-56400,0))
        assert np.all((a['charge']==a['formed']*24+a['births']*340))
        assert np.all((a['timeline'][:,0,:4]==np.array([1,1,0,56400])))
        assert not np.any(np.diff(a['timeline'][:,:,0],axis=1)>0)
    def test02_physics(self):
        z=check()
        assert z['main']['idle']['alive']==0 and z['main']['constant']['max_R']==z['main']['scalar_hill']['max_R']==0
        assert z['mean_R_ratio']>=3 and z['lower95_learning_minus_3x_reflex']>0
        assert z['utc']<load("selection/cloud/receipt.json")['utc_start']
        assert z['utc']<load("selection/local/receipt.json")['utc_start']
    def test03_clear_cut_pairing(self):
        for k in ['solo','pvp','orbit']:
            a=self.tables[k]
            for x in [1,2]:
                assert np.array_equal(a['prefix'][0],a['prefix'][x])
                assert np.array_equal(a['timeline'][0,:,:5],a['timeline'][x,:,:5])
            if k!='orbit':
                assert np.all(a['count'][3:5]==1)
                assert np.all(a['formed'][5]==0)
    def test04_external_equivariance(self):
        for k in ('solo','pvp'):
            p=self.tables[k]
            for test in [10,16]:
                for col in ['R','energy','travel','soft','hard','acid','hurt','motor','rent','rates','timeline','births']:
                    assert np.array_equal(p[col][0],p[col][test]),(col,k,test)
    def test05_samples(self):
        f=load('FROZEN.json')
        assert f['design']==manifest()
        used=set()
        for k,m in f['design'].items():
            worlds=set(range(m['first'],m['last']+1))
            assert min(worlds)>=50000000 and not (used&worlds)
            used.update(worlds)
        assert len(used)==2304
        runs,overlap=read_files()
        assert overlap>0
        for run in runs:
            equal(run['pop'][0,0],run['pop'][0,1])
        x=load("selection/GENOMES.json")
        assert x["selection_births"]==POP*SITES*GENS*WORLDS*2
        pop,_=ancestry(runs)
        for i,name in enumerate(['DNA_B.bin','DNA_Unicell.bin']):
            s=np.array(x['runoff_ledger'][i])[:,0]
            assert (SEL/name).read_bytes()==pop[i,s.argmax()].tobytes()
            assert (SEL/name).stat().st_size==80
    def test06_two_replays(self):
        from engineering import audit_replays
        assert audit_replays()==load('replay_audit.json')
    def test07_capacity_exact_contrasts(self):
        for level in ['low','medium','high']:
            a=self.tables[level]
            assert not (a['peak']>np.array(CAPS)[:,None]).any()
            b=(a['hard']-2*a['first_hard'])*55250-(a['acid']-2*a['first_acid'])*8500
            delta=b[3]+2*b[4]-b[1]-2*b[0]
            approx=dict(comparisons(self.tables))[level+'/capacity_net_change']
            assert np.allclose(delta/3840,approx,rtol=0,atol=1e-10)
            assert np.all(a['timeline'][:,:,0,1]==1)
    def test08_holm(self):
        rows=load('tests.json')
        names=dict(comparisons(self.tables))
        assert len(rows)==len(names)==29
        high=0
        for k,row in enumerate(sorted(rows,key=lambda x:x['p'])):
            high=min(1,max((len(rows)-k)*row['p'],high))
            assert high==row['holm'] and row['mean']==names[row['name']].mean()
            assert row['pass']==bool(row['mean']>0 and high<=.05)
            assert row['tie']+row['win']+row['loss']==row['n']
    def test09_real_micro(self):
        positions=load("primary.json")["picks"]
        frames=np.memmap(OUT/"frames.bin",dtype=MICRO,mode="r").reshape(len(positions),768)
        for i,(_,pos) in enumerate(sorted(positions.items(),key=lambda r:r[1])):
            a=frames[i]; b=self.raw[pos]
            assert a[-1]['e']==b['energy'] and a[-1]['soft']==b['soft']
            assert a[-1]['hard']==b['hard'] and a[-1]['acid']==b['acid']
            assert np.all(a['n']>=1) and a['n'].max()==b['peak']
            assert np.array_equal(a['e'][47::48],b['timeline'][1:,3])
            assert np.all(a['edges']==np.count_nonzero(a['arcs'],axis=(1,2)))
    def test10_software(self):
        from ast_gate import audit
        assert audit()==load('ast.json')
        for r in load('latency.json'):assert r['p95_ns']<1500000
        assert sha(OUT/'upstream.before.json')==sha(OUT/'upstream.after.json')
    def test11_disclosure(self):
        for r in ('sweep576','flux768'):
            d=load('counterexamples.json')[r]
            assert 0<d['positive']<=d['survive']<=d['n']==8192
            assert d['positive']==sum(d['positive_hard'])
        with np.load(OUT/'counterexamples.npz') as f:
            assert np.array_equal(f['blind'][0,:,0],np.maximum(0,f['blind'][0,:,10]-56400))
    def test12_counts(self):
        s=load('selection/GENOMES.json')
        a=load('selection/CANARY.json');b=load('selection/OTHER_CPU.json')
        assert a['steps']+b['steps']==sum(s['actual_steps_per_treatment'])
        assert a['births']+b['births']==s['selection_births'] and a['delta_bytes']==b['differences']==0
if __name__=='__main__':unittest.main()
