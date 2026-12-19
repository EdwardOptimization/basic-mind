from deploy import *
from analysis import sizes,big,small,trees,load
def diff(a,b):return float(np.max(np.abs(a-b)))
@t.no_grad()
def stars(canonical=True):
    maxima=[0.,0.,0.]
    for seed in seeds:
        for k in [2,3]:
            from export import frozen
            net=frozen(seed,k) if canonical else read(seed,k)
            for degree in [4,6,10]:
                n=degree+1
                t.manual_seed(seed)
                x=.2*t.randn(1,4,n,8,device=D)
                G=x.new_zeros(1,4,n,n)
                G[:,:,1:,0]=1
                a=t.randn_like(x[...,0])
                goal=t.randn(6,1,4,n,device=D)
                noise=t.randn(2,K,4,n,device=D)
                def trial(g):
                    if canonical:g=g.contiguous()
                    bank=Causal(net,x,[params])
                    out=net(x,a,t.zeros_like(x),g)
                    action,cost=local(x,g,bank.predict,goal,a,noise,.3,.006,local_hp(x,[config],g),[])
                    peak=bank.update(x,shell(x,action),g,x,0,False)
                    return [cat(out[0],out[1][...,None]),action,t.cat([v.flatten() for v in (*bank.state(),cost,peak)])]
                for i,(u,v) in enumerate(zip(trial(G),trial(G.mT))):
                    assert t.isfinite(u).all() and t.isfinite(v).all()
                    maxima[i]=max(maxima[i],float((u-v).abs().max()))
    if canonical:assert max(maxima)<1e-6,maxima
    return maxima

@t.no_grad()
def run():
    check_mode()
    assert sha('deploy.py')==Path('deploy.sha').read_text().strip()
    assert all(sha(p)==h for p,h in cfg['sha'].items())
    counts={};peak=0
    for seed in seeds:
        for k in range(4):
            net=read(seed,k)
            counts[names[k]]=count(net)
            if k:
                info=json.load(open(f'raw/fit{seed}_{k}.json'))
                assert info['lock']==sha('frozen.json') and info['hash']==sha(weight(seed,k))
                assert info['count']==counts[names[k]] and len(info['loss'])==480 and np.isfinite(info['loss']).all()
                peak=max(peak,info['peak'])
    from layout import canonical
    for row in Path("layout.sha").read_text().splitlines():
        h,p=row.split()
        assert sha(p)==h
    audit=stars()
    raw_stars=stars(False)
    layout=canonical()
    paths=list(Path('raw').glob('*.npz'))
    assert len(paths)==12+15*20+70
    for path in paths:
        with np.load(path) as f:
            grad,bw,mem=f['audit']
            assert not grad and not bw and str(f['lock'])==sha('frozen.json')
            peak=max(peak,int(mem))
            assert all(np.isfinite(f[k]).all() for k in f.files if k!='lock')
    errors={};reroot={name:0 for name in names};archive=[];traces=[]
    for label in sizes:
        n=num(label)
        with load(label) as f:
            S,U=f['s'],f['a']
            assert S.shape==(201,64,n,8)
            if label=='Spider9':
                assert f['A'][1:].argmax(1).tolist()==[0,0,1,1,2,2,3,5]
            else:
                # Direct B1 archive when present. Remaining explicit chain controls use pristine B1.
                if label in ['C5','C7','C9']:
                    orig={}
                    exec((B1/'soup_env.py').read_text(),orig)
                    s,a,*_=orig['sim'](92000+n,n,64,200,p=list(range(-1,n-1)))
                    s,a=s.cpu().numpy(),a.cpu().numpy()
                else:
                    key={'Y5':'Y','Tree7':'Limbs'}.get(label,label)
                    with np.load(B1/f'raw/{key}.npz') as old:s,a=old['s'],old['a']
                errors[label]=max(diff(s,S),diff(a,U))
        for seed in seeds:
            if label in big:
                for k in range(4):
                    with load(f'{label}_{seed}_{k}_0') as x,load(f'{label}_{seed}_{k}_1') as y:
                        reroot[names[k]]=max(reroot[names[k]],*(diff(x[v],y[v]) for v in 'pro'))
            if label in small+big+trees:
                with load(f'walk_{seed}_{label}') as f:
                    assert f['data'].shape==(600,8,24)
                    trace=f['trace']
                    p,s,_,e=pure(t.tensor(f['codes'],device=D),t.tensor(trace[..., [1,4,5,7]],device=D))
                    for key,val in zip(['pair','sign','g'],[p,s,e]):
                        assert (f[key][1::2]==val.cpu().numpy()).all()
                        assert (f[key][::2]==f[key][0]).all()
                    if label!='Spider9':
                        with np.load(f'../b5_formal_zero_prior_blind/raw/{seed}_A_{n}.npz') as old:
                            traces.append(diff(old['trace'],trace))
                            assert (old['graphs'][[0,2]]==f['g'][:2]).all()
                            archive.append((f['data'][300:,:2].astype(float)-old['data'][300:,:,:,0][:,[0,2]]).mean((0,2)))
            if label in trees+big:
                assert load(f'track_{seed}_{label}')['data'].shape==(240,5,24,n)
    peak=max(peak,t.cuda.max_memory_reserved())
    assert max(errors.values())==0 and peak<3e9
    check_mode()
    return dict(physics=errors,params=counts,reroot=reroot,stars=audit,raw_stars=raw_stars,canonical=layout,peak=peak,nonfinite=0,calls=calls,tf32=False,deterministic=True,fp32=True,archive_trace_max=max(traces),archive_speed_delta=np.mean(archive,0).tolist(),batches=len(paths),gpu=t.cuda.get_device_name())
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()):
        json.dump(run(),open('results/audit.json','w'),indent=2)
