"""Second verification of all discrete offspring without calling the worker's genetic functions."""
import json
import statistics
import math
import numpy as np
from ..collect import RESULTS,sha


def returns(values):
    # Score without invoking any part of the worker. Robustness operates on
    # panel-wise *net* returns, never on a success or an internal feature.
    med = [statistics.median(map(float, axis)) for axis in zip(*(q[:4] for q in values))]
    income = []
    for row in values:
        gain = [.12*math.tanh((float(r)-c)/.12) for r,c in zip(row[:4],med,strict=True)]
        income.append(round(10000*(sum(med)/4 + .2*sum(gain) + .2*min(gain))))
    return income


def trace_line(file,index):
    with np.load(file,allow_pickle=False) as arc:
        history,raw,paid,last=(arc[k] for k in ("population","returns","fitness","champion"))
    assert raw.shape==(32,32,5) and np.isfinite(raw).all()
    assert history.shape==(32,32,32) and history.dtype==np.int8
    draw = np.random.default_rng([2655801,index])
    dna = draw.integers(-36,37,(32,32),dtype=np.int8)
    dna[0]=0
    assert np.array_equal(dna,history[0])
    selected=[]
    for i,(pool,gains,amounts) in enumerate(zip(history,raw,paid,strict=True)):
        # The fifth column describes changes in the planned motor program. It is never paid.
        income=returns(gains)
        assert income==amounts.tolist()
        ranked=sorted(range(32),key=lambda agent:(-income[agent],agent))
        selected.append(ranked[0])
        if i==31:
            assert np.array_equal(pool[ranked[0]],last)
            continue
        dst=history[i+1]
        assert np.array_equal(dst[:4],pool[ranked[:4]])
        draw=np.random.default_rng([15413,index,i])
        parents=draw.integers(8,size=(2,32))
        crossover=draw.integers(2,size=(32,32))
        decisions=draw.random((32,32))
        micro=draw.integers(-4,5,size=(32,32))
        macro=draw.integers(-24,25,size=(32,32))
        for child in range(4,32):
            for locus in range(32):
                query=(child,locus)
                parent=ranked[parents[1-int(crossover[query]), child]]
                value=int(pool[parent,locus])
                if decisions[query]<.13:
                    value+=int(micro[query])
                if decisions[query]<.035:
                    value+=int(macro[query])
                assert int(dst[query])==max(-96,min(96,value))
    return dict(sha256=sha(file),index=index,choices=selected,champion=last.tolist())


def verify(data):
    root=RESULTS/"meta"
    protocol=json.loads((root/"PROTOCOL.json").read_text())
    records={}
    for device,shard in protocol["device_shards"].items():
        records[device]=[trace_line(root/device/f"line{i:02d}.npz",i) for i in shard]
    all_champs={}
    for device,earned in records.items():
        for line in earned:
            i=line["index"]
            expected=(line["choices"],line["champion"])
            assert all_champs.setdefault(i,expected)==expected
    assert set(all_champs)==set(range(12))
    with np.load(root/"final/tournament.npz",allow_pickle=False) as arc:
        table=arc["returns"]
        assert table.shape==(16,13,5)
        score=returns([[sum(float(v) for v in table[:,i,j])/16 for j in range(4)] for i in range(13)])
        assert score==arc["fitness"].tolist()
        for i in range(12):
            assert arc["codes"][i+1].tolist()==all_champs[i][1]
        best=max(range(12),key=lambda j:score[j+1])
        assert best+1==int(arc["chosen"])
        assert (root/"G3D.i8").read_bytes()==arc["codes"][best+1].tobytes()
    count=sum(len(v) for v in records.values())
    data["ancestry.json"]=dict(verified_shards=count,including_duplicates=count-len(all_champs),
        rankings=32*count,alleles_reconstructed=31*32*32*count,final_select=best,score=score,
        assurance="Independent reconstruction from return vectors, signed bytes and draw streams. No refitting or repeated GPU rollouts.",
        histories=records)
