"""Second analyst. Only A100 original life receipts; no imports from the primary scoring pipeline."""
import numpy as np,sys,hashlib,csv,json
from pathlib import Path
from math import isclose
def test(v):
    # A sign-flip is subtraction of twice the chosen subset from the observed sum.
    combinations=[0]
    for d in v:
        combinations+=[x+int(d) for x in combinations]
    assert len(combinations)==65536
    return sum(n<=0 for n in combinations)
def order_statistic(r,per_mille):
    num=(len(r)-1)*per_mille
    index,mod=divmod(num,1000)
    return float((int(r[index])*(1000-mod)+int(r[index+1])*mod)/1000)
def evidence(vector):
    # Multiplicities instead of advanced indexing and a separate exact rank calculation.
    samples=np.random.Generator(np.random.PCG64(122013)).integers(16,size=1600000).reshape(100000,16)
    freq=np.stack([(samples==k).sum(axis=1) for k in range(16)],axis=1)
    assert np.all(freq.sum(axis=1)==16)
    bootstrap=freq@vector
    total=16*512*3*64
    out=[]
    for j,x in enumerate(vector.T):
        hits=test(x);p=min(1.,hits*10/65536.)
        values=sorted(map(int,bootstrap[:,j]))
        low=order_statistic(values,5)/total
        high=order_statistic(values,995)/total
        avg=sum(map(int,x))/total
        out.append(dict(wins=int(sum(x>0)),ties=int(sum(x==0)),tail=hits,p=hits/65536,p_adjusted=p,
                   lower=low,upper=high,difference=avg,passed=avg>0 and p<=0.05 and low>0))
    return out,hashlib.sha256(bootstrap.astype('<i8').tobytes()).hexdigest()
def inspect(root,summary,dest):
    references=['tuned','blank','sham','v1','D118','no_plan','no_branch','blind','bill']
    chart=np.zeros((16,10),np.int64)
    actual={}
    for panel in ('single','triple','novel','easy'):
        m=17 if panel=='single' else 15
        results=np.empty((16,m,4),np.int64)
        for i in range(16):
            funds=np.zeros((m,4),np.int64)
            for offset in range(512*i,512*i+512,64):
                file=root/'a100/out'/(panel+f'_{offset:04}.npz')
                with np.load(file,allow_pickle=False) as packet:r=packet['stats'].astype(np.int64)
                assert r.shape==(m,64,36)
                danger=r[:,:,9]
                expense=r[:,:,7]+6*r[:,:,12]+r[:,:,5]+40*r[:,:,2]
                gross=r[:,:,8]-danger-expense
                end=32768+gross
                assert (end==r[:,:,0]).all()
                survived=(r[:,:,26]==0)
                assert np.array_equal(survived,end>0)
                valid=np.where(survived&(end>32768),gross,0)
                assert np.array_equal(r[:,:,1],valid)
                funds+=np.column_stack([a.sum(1) for a in (valid,danger,survived,r[:,:,3])])
            results[i]=funds
            if panel!='easy':
                for k,j in enumerate([1,2,3,4,5,9,10,11,12]):
                    chart[i,k]+=funds[0,0]-funds[j,0]
                chart[i,9]+=funds[9,1]-funds[0,1]
        actual[panel]=results
    actual['main']=actual['single'][:,:15]+actual['triple']+actual['novel']
    names=['v2','tuned','blank','sham','v1','D118','fixed','repeat','fixed24',
           'no_plan','no_branch','blind','bill','no_fuel','no_share','comfort','comfort_fixed']
    data=list(csv.DictReader((summary/'origin.csv').open()))
    assert len(data)==sum(x.shape[0]*x.shape[1] for x in actual.values())
    seen=set()
    for row in data:
        label=row['panel'];i=int(row['origin']);j=names.index(row['arm'])
        assert (label,i,j) not in seen
        seen.add((label,i,j))
        assert tuple(actual[label][i,j])==tuple(int(row[f]) for f in ['R_ticks','damage_ticks','survivors','moves'])
    fixed=json.loads((summary/'verdict.json').read_text())
    given=fixed['tests']
    assert [x['ref'] for x in given]==references+['no_plan']
    assert [x['measure'] for x in given]==['R']*9+['injury']
    paired=list(csv.DictReader((summary/'numerators.csv').open()))
    for i,ns in enumerate(paired):
        assert int(ns['seed'])==i
        for k,x in enumerate(given):assert int(ns[x['name']])==int(chart[i,k])
    rechecked,fingerprint=evidence(chart)
    assert fingerprint==fixed['receipt']['totals']
    for x,y in zip(given,rechecked,strict=True):
        for k,v in y.items():
            assert isclose(v,x[k],abs_tol=1e-10,rel_tol=1e-14),(k,v,x[k])
    with (dest/'independent.json').open('x') as f:
        json.dump(dict(life_count=507904,origin_rows=len(seen),numerators=chart.tolist(),
                       bootstrap_sha=fingerprint,verified=rechecked),f,indent=1)
    print('A100 independently reconstructed all birth returns, origins, ten paired vectors, exact tails and bootstrap')
if __name__=='__main__':inspect(*(Path(d).resolve() for d in sys.argv[1:]))

