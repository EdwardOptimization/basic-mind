"""Independent assertions for the sealed campaign; no simulator allocated here."""
import collections, csv, json, math, sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pin import OUT,HEAD,sha
from seal_inputs import verify_lock,MARK,F
from readout import N,DOMS,ARM,exact,reliable,holm,records,calibration
from pedigree import read_files, ancestry, unpack
from ast_gate import audit


@pytest.fixture(scope="session")
def data():
    return records()


def test_boundaries_and_freeze():
    manifest=verify_lock()
    assert len(manifest["inputs"])>=40
    assert MARK.exists() and sha(F)==json.loads(MARK.read_text())['seal']
    assert (OUT/"upstream.before.json").read_bytes()==(OUT/"upstream.after.json").read_bytes()
    upstream=json.loads((OUT/"upstream.before.json").read_text())
    assert upstream["public"]["head"]==HEAD
    assert len(upstream["archive"])==198
    assert sum(upstream["v4_verified"].values())==1560
    worlds=json.loads((OUT/"worlds.json").read_text())
    ids=sum(worlds.values(),[])
    assert len(ids)==len(set(ids))==7*256 and min(ids)>50000000
    assert all(len(worlds[k])==256 for k in DOMS)
    individual=(OUT/"selection/G.bin").read_bytes()
    assert len(individual)==16
    assert len(unpack(np.frombuffer(individual,np.uint8))[0])==32


def test_online_ast():
    actual=audit()
    assert actual==json.loads((OUT/"ast.json").read_text())
    assert actual["kernel.hpp"]["functions"].count("local")==1
    assert not any(x["violations"] for x in actual.values())
    assert all(x['p95_us']<1500 for x in json.loads((OUT/"latency.json").read_text()))
    cases=json.loads((OUT/"fixtures.json").read_text())
    assert len(cases)==4
    assert {c["test"] for c in cases}=={"unit","apparatus"}
    for t in ("unit","apparatus"):
        raw,san=[c["result"] for c in cases if c["test"]==t]
        assert raw==san
    assert "signed equivariance" in cases[0]["result"]
    assert cases[-1]["result"].count("goal_zero_input=0")==3


def test_overlap_and_surplus():
    books,overlap=read_files()
    assert len(books)==8 and overlap>0
    short,idx=ancestry(books)
    archive=OUT/"selection"
    sel=json.loads((archive/"GENOMES.json").read_text())
    assert sel["selection_births"]==12582912
    assert sel["overlap_births"]==1572864
    assert sel["overlap_generations"]==256
    for b in books:
        assert np.array_equal(b["pop"][0,0],b["pop"][0,1])
        x=b["totals"]
        assert np.all(x[...,6]==64+x[...,4]-x[...,5])
        assert np.all(x[...,2]+x[...,3]<=64)
        assert not x[:,1,:,4].any()
        assert np.count_nonzero(x[:,0,:,4])>0
    for u,name in enumerate(("G.bin","Unicell.bin")):
        scores=[row[0] for row in sel["runoff_ledger"][u]]
        best=scores.index(max(scores))
        assert short[u,best].tobytes()==(archive/name).read_bytes()
        assert sel["winners"][name]["row"]==int(idx[u,best])
        assert sel["winners"][name]["site"]==best//4


def test_exposure_and_absorbing_costs(data):
    for j,r in enumerate(data):
        # Verify by independent survivor bookkeeping, including trial of death.
        alive=np.ones(r.shape[:2],dtype=bool)
        for k in range(33):
            z=r[:,:,k]
            assert np.array_equal(alive,z.issued>0)
            assert np.all(z.solved<=alive)
            assert np.array_equal(z.sha.view("S32")!=b"",alive)
            if j<3:assert np.array_equal(alive & (z.peak>z.limit_value),alive & (z.broken>0))
            alive &= z.live.astype(bool)
            assert not z.solved[~alive].any()
        assert np.all(r.broken[:,:,-1]==np.sum(r.active*r.broken,axis=2))
        assert np.all(r.starved[:,:,-1]==np.sum(r.active*r.starved,axis=2))
        assert np.max(r.ticks_total)<=2112
        assert np.all(np.sum(r.issued,axis=2)==r.ticks_total[:,:,-1])
        if j==2:
            assert np.all(r.rewired[:,:,:16]==0)
            assert np.array_equal(r.rewired[:,:,16:],r.active[:,:,16:])


def test_clamps_and_differentiation(data):
    for z in data[:3]:
        for a in (1,3):
            assert np.array_equal(z[:,0].sha,z[:,a].sha)
            assert np.array_equal(z[:,0].solved,z[:,a].solved)
        assert z[:,0].divisions.sum()==0
        assert z[:,5].divisions.sum()>0
        assert np.all(z[:,0].participation==0)
        assert z[:,0].plastic_moves.sum()>0 and z[:,4].plastic_moves.sum()==0
        assert np.array_equal(z[:,0].adult_bytes,64*z[:,0].N+128*z[:,0].edges)
    for panel in data:
        lifetime=panel[:,0]
        assert not np.any(lifetime.internal)
        assert np.array_equal(lifetime.N,lifetime.active)


def test_aggregate_and_halving(data):
    table=list(csv.DictReader((OUT/'score/curves.csv').open()))
    assert len(table)==22*33
    for rec in table:
        panel=DOMS.index(rec['domain'])
        group=ARM.index(rec['arm'])
        tick=int(rec["completed_prior"])
        sample=data[panel][:,group,tick]
        assert int(rec["passed"])==int(sample.solved.sum())
        assert int(rec["cumulative_broken"])==int(sample.broken.sum())
        assert float(rec["rate"])==int(rec["passed"])/N
        assert int(rec["surviving"])+int(rec["cumulative_broken"])+int(rec["exhausted"])==N
    for panel in data[:3]:
        for arm in range(len(ARM)):
            x=panel[:,arm]
            above=x.solved.mean(axis=0)>=.60
            t=next((j+1 for j in range(2,len(above)) if all(above[j-2:j+1])),None)
            assert reliable(x)[0]==t
    decision=json.loads((OUT/'score/decision.json').read_text())
    qualifying=[]
    for panel,d in zip(data[:3],DOMS):
        a,steps=reliable(panel[:,0])
        comparisons=[reliable(panel[:,k]) for k in [5,6]]
        if a is not None and all(t is not None and t>=a*2 and work>=2*steps for t,work in comparisons):
            qualifying.append(d)
        assert decision["sample_halving"][d]["grown_round"]==a
    assert qualifying==decision["halving_domains"]
    assert decision["criterion_7_2"]==(len(qualifying)>=2)


def grouped_exact(x):
    # A different algorithm: one binomial factor per distinct absolute difference.
    poly={0:1}; n=0
    for dx,mult in collections.Counter(int(abs(a)) for a in x if a).items():
        p=collections.defaultdict(int)
        for k in range(mult+1):
            for m,c in poly.items():
                p[m+(2*k-mult)*dx]+=c*math.comb(mult,k)
        n+=mult;poly=p
    return sum(c for m,c in poly.items() if m>=sum(x))/(1<<n)


def test_exact_holm_independent(data):
    assert exact([1,1,0])==.25 and exact([0,0])==1
    assert holm([.05,.02,.09])==[.10,.06,.10]
    rows=list(csv.DictReader((OUT/'score/holm.csv').open()))
    assert len(rows)==39
    ps=[]
    for rec in rows:
        panel=data[DOMS.index(rec["domain"])]
        x=panel[:,0]
        if rec["against"]=="same":
            delta=x.solved[:,25:].sum(1)-x.solved[:,:8].sum(1)
        else:
            y=panel[:,ARM.index(rec["against"])]
            if rec["metric"]=="solved_sum":delta=(x.solved-y.solved).sum(1)
            else:delta=y.broken[:,-1]-x.broken[:,-1]
        p=grouped_exact(list(delta))
        assert float(rec["p"])==p
        ps.append(p)
    for rec,p in zip(rows,ps):
        corrected=min(1,max(q*sum(s>=q for s in ps) for q in ps if q<=p))
        assert corrected==float(rec["p_holm"])
        assert rec["significant"]==str(corrected<.05)


def test_socket(data):
    wire=calibration()
    assert len(wire)==6
    assert all(0<r["updated"]<=r["opportunities"] for r in wire)
    assert all(r["passed"] and r["late"]>r["early"] for r in wire)
    for panel in data:
        assert panel.shape[0]==256


def test_replay_identity():
    receipts=[json.loads((OUT/"assay"/(tag+".json")).read_text()) for tag in ("primary","replay1","replay2")]
    assert len(set(doc["runs"][0]["pid"] for doc in receipts))==3
    for doc in receipts:
        assert doc["workers"]==16 and doc["records"]==receipts[0]["records"]
        for key,rec in doc["records"].items():
            f=OUT/"assay"/key
            assert sha(f)==rec["sha256"] and f.stat().st_size==rec["bytes"]


def test_separate_input_reversal_bench():
    rows=list(csv.DictReader((OUT/"diagnostic"/"directions.csv").open()))
    assert len(rows)==6
    for row in rows:
        lower=min(float(row[k]) for k in ("lower_time","lower_off","lower_gap"))
        assert str(lower>0)==row["consistent"]
    raw=np.loadtxt(OUT/"diagnostic/balanced.csv",delimiter=",",skiprows=1)
    assert raw.shape==(3*256*2*2*8,8)
    assert raw[:,1].min()>=62000000 and raw[:,1].max()<63000000
    fixed=raw[raw[:,2]==1]
    assert np.array_equal(fixed[:,5],fixed[:,6])
    assert len(list(csv.DictReader((OUT/"score/holm.csv").open())))==39


def test_passive_observations_match_main(data):
    from passive import summarize
    rec=json.loads((OUT/'diagnostic/telemetry.json').read_text())
    assert rec['panel_sha256']==sha(OUT/'assay/panel.bin')
    assert rec['panel_bytes']==(OUT/'assay/panel.bin').stat().st_size
    metrics=summarize(OUT/'diagnostic/telemetry.csv')
    total=0
    for i,dom in enumerate(DOMS):
        for field,item in rec['domains'][dom].items():
            assert metrics[dom][field]==item
        v=metrics[dom]
        assert v['positive_ticks']==0 and v['peak_pressure']<0
        assert v['min_cell_mean']>=-173
        if i<3:total+=v['eligible_ticks']
        if i<2:
            # H1/2 retain their within-trial goal event after first crossing.
            y=data[i][:,0]
            assert v['strictly_after_first_hit']['count']==int((np.maximum(0,y.passes-1)*y.outputs).sum())
    assert total==856403
    # For the selected signed DNA, with m = -mean, activity >= m and |feeling| <= 256.
    bound=[-16-b//8+(7*b)//32 for b in range(175)]
    assert max(bound[:174])==0 and bound[174]==1
