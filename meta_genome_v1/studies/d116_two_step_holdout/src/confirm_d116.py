"""Independent statistics from recorded motor choices and consequences. No experiment imports."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
def agree(a,b):np.testing.assert_allclose(a,b,atol=2e-10,rtol=0)
def read(path):return json.loads(path.read_text())
def when(key,channel):
    # Separate scalar reconstruction for all switch points.
    a=(int(key)+1821285621*channel)&4294967295
    a^=a//65536;a=(a*2146121005)&4294967295
    a^=a//32768;a=(a*2221713035)&4294967295
    a^=a//65536
    return a%128
def quantile(vector,q):
    z=np.sort(vector)
    t=q*(len(z)-1)
    i=int(t)
    return z[i]+(z[i+1]-z[i])*(t-i)
def tests(delta,observed):
    samples=np.random.default_rng(1160913).choice(16,(100000,16),replace=True)
    passed=[]
    assert len(observed)==8 and delta.shape==(16,8)
    names=['tuned','blank','sham','repeat24','probe_changes','earlier','after_return','less_injury']
    for j,item in enumerate(observed):
        assert item['key']==names[j]
        dif=delta[:,j]
        agree(dif,item['values'])
        agree(dif*item['denominator'],item['numerators'])
        subsets=np.zeros(1)
        for value in dif:subsets=np.concatenate((subsets,subsets+value))
        tail=np.count_nonzero(subsets<=0)
        adjust=min(1.,tail/8192)
        draws=dif[samples].mean(1)
        lower=quantile(draws,.00625)
        agree([dif.mean(),np.count_nonzero(dif>0),tail,tail/65536,adjust,lower,quantile(draws,.025),quantile(draws,.975)],
              [item[k] for k in ('mean','positive','tail','raw','adjusted','lower','lo','hi')])
        ok=bool(dif.mean()>0 and lower>0 and adjust<=.05)
        assert ok==item['passed']
        passed.append(ok)
    return passed,samples
def run(r):
    setup=read(r/'design.json')
    stat=read(r/'statistics.json')
    cross=read(r/'cross.json')
    names=setup['arms']
    assert names==stat['arms'] and len(names)==33
    assert names[:7]==['v1','repeat24','narrow','loop24','sham','blank','tuned'] and names[-1]=='fork_no_seek'
    assert len(cross['panels'])==16 and cross['worlds']==8192 and cross['attempts']==276824064
    assert cross['byte_count']==276824064*128 and cross['blocks']==128 and cross['arrays']==128
    assert cross['design']==hashlib.sha256((r/'design.json').read_bytes()).hexdigest()
    got=[]
    with (r/'per_seed.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==16*33
    groups={field:np.full((16,33),np.nan) for field in stat['means']}
    summary=np.zeros(4,dtype=np.int64)
    nulls=np.zeros(2,dtype=np.int64)
    adjusted=[]
    exposure=0
    for s in range(16):
        with np.load(r/'fields'/f'rtx_{s:02}.npz') as f:
            raw=f['records'];world=f['worlds'];words=f['trace'];g=f['genomes']
        with np.load(r/'fields'/f'a100_{s:02}.npz') as f:
            assert 'A100' in str(f['device'])
            for key,actual in (('records',raw),('worlds',world),('trace',words),('genomes',g)):
                artifact=f[key]
                assert artifact.shape==actual.shape and artifact.dtype==actual.dtype
                assert np.array_equal(artifact,actual)
        got.append(g[:-1].tobytes())
        np.testing.assert_array_equal(g[-1,:200],g[0,:200])
        assert int.from_bytes(g[-1,200:].tobytes(),'little')==2**30
        y=g[0].copy();y[84:104]=0
        np.testing.assert_array_equal(g[names.index('cut_brake')],y)
        assert hashlib.sha256(words.tobytes()).hexdigest()==cross['panels'][str(s)]['digest']['trace']
        at=np.array([384+when(k,201) for k in world[:,0]])
        back=np.array([768+when(k,202) for k in world[:,0]])
        pos=np.arange(512)[:,None]
        start=at[:,None]+np.arange(128)
        old=start-128
        again=back[:,None]+np.arange(128)
        exposure+=int((raw[0,:,36]>0).sum())
        for j,name in enumerate(names):
            code=words[j]
            a=code%8
            b=(code//8)%8
            outcome=(code//64)%4
            np.testing.assert_array_equal(outcome==0,(a==0)|(b==0))
            pay=np.asarray([4,2,24,-48],np.int8)[outcome]
            win=outcome==2;hurt=outcome==3
            def pair(shift):
                x=(code>>shift)&3
                return (x==3).astype(np.int16)+(x>0).astype(np.int16)
            request=pair(8);changed=pair(10);blocked=pair(12)
            def delay(t):
                mask=win[pos,t]
                return np.min(np.where(mask,np.arange(128),128),axis=1)
            elapsed=delay(start)
            if j in (0,32):nulls[0 if j==0 else 1]+=np.count_nonzero(elapsed==128)
            if j==0:
                summary+=[request[pos,start].sum(),changed[pos,start].sum(),elapsed.size*256,changed[pos,start].sum()]
                if np.any(elapsed<128):
                    hits=np.where(elapsed<128)[0];assert win[hits,at[hits]+elapsed[hits]].all()
            if j==32:
                assert not changed[pos,start].any()
                for q,t in enumerate(at):assert np.array_equal(words[0,q,:t],code[q,:t])
            def per_move(v):return v.mean()*50
            def rate(v):return v.mean()*100
            D={'net':pay.mean(),'hurt':rate(hurt),'win':rate(win),'comfort':rate(outcome==0),
                'request':per_move(request),'seek':per_move(changed),'block':per_move(blocked),
                'lag':elapsed.mean(),'reach':rate(elapsed<128),'post_req':per_move(request[pos,start]),
                'post_brake':per_move(blocked[pos,start]),'rest_lag':delay(again).mean(),'last':pay[:,-128:].mean()}
            for tag,idx in [('pre',old),('post',start),('rest',again)]:
                D[tag]=pay[pos,idx].mean();D[tag+'_hit']=rate(win[pos,idx])
                D[tag+'_harm']=rate(hurt[pos,idx]);D[tag+'_seek']=per_move(changed[pos,idx])
                if tag!='rest':D[tag+'_both']=rate(outcome[pos,idx]!=0)
            t=raw[j].sum(0,dtype=np.int64)/512
            for col,key in [(8,'growth'),(9,'replace'),(10,'fold'),(36,'after12'),(12,'credited'),
                            (13,'edits'),(18,'bytes'),(21,'final'),(17,'reads'),(19,'peak'),(34,'fractional')]:
                D[key]=t[col]
            D['parent']=t[33]*100/2048;D['sense']=t[16]/2048;D['untried_active']=t[39]*100/2048
            assert (code>>14).sum()==raw[j,:,12].sum()
            observed=rows[33*s+j]
            assert name==observed['arm'] and int(observed['seed'])==s
            assert set(D)==set(groups)
            agree(list(D.values()),[float(observed[k]) for k in D])
            for k,v in D.items():groups[k][s,j]=v
        diff=lambda key,j:groups[key][s,0]-groups[key][s,j]
        adjusted.append([diff('net',6),diff('net',5),diff('net',4),diff('net',1),groups['post_seek'][s,0],
                         -diff('lag',32),diff('post',32),-diff('hurt',names.index('cut_brake'))])
    assert hashlib.sha256(b''.join(got)).hexdigest()=='8940f0076f9e3c357cde25da3b4be6bbaeb96815ec9e975fb9a243699a04b3df'
    results,samples=tests(np.asarray(adjusted),stat['criteria'])
    assert stat['hard']==[all(results[:3]),results[3],all(results[4:]),True]
    assert exposure==stat['detail']['world_use']
    agree(nulls,stat['detail']['paired_no_success'])
    agree(summary,[stat['detail'][x] for x in ('request','changed','post_decisions','active')])
    for k,x in groups.items():agree(x.mean(0),stat['means'][k])
    checks=0
    for j,name in enumerate(names[1:],1):
        for key,item in stat['pairs'][name].items():
            d=groups[key][:,0]-groups[key][:,j]
            y=d[samples].mean(1)
            agree([d.mean(),quantile(y,.025),quantile(y,.975)],item)
            checks+=1
    assert checks==288
    print('independent recovery from 276824064 action pairs,',len(rows)*len(groups),'seed statistics,',checks,'secondary comparisons')
    print('all eight exact tails, intervals, bounds and combined conclusions checked')
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
