"""Independent compact-tape reader. No policy execution, only clamped physics, money, and matching."""
from transport122 import *
import tempfile,csv
COUNTS=('at_risk survivor begin end net ticks moves contact food injury base upkeep think motion hits heavy '
        'plans veto known knownveto danger dangerveto init evict folds branch sleep wake active occupied parent '
        'transition gap forecast correct front back wait observed pairs_fresh fresh_harm pairs_parallel '
        'parallel_harm pairs_awake awake_harm draws withdraw shared pair_nonzero ready back_samples '
        'risk_cost branch_hits branch_heavy').split()
SLOTS=('all','prefix','after','before128','initial128','last128','edge1','edge2','edge3','edge4','edge5','edge6')
assert len(COUNTS)==54 and len(SLOTS)==12 and len(set(COUNTS))==54
idx=COUNTS.index
def verifier(tmp):
    lib=Path(tmp)/'reader.so'
    assert not lib.exists()
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-shared','-fopenmp','-fPIC',
                    str(HERE/'recount.cc'),'-o',str(lib)],check=True)
    f=ct.CDLL(str(lib)).recount
    p=ct.c_void_p;i=ct.c_int
    f.argtypes=[p,p,p,p,i,i,i,i,p,p];f.restype=i
    return f
def csvout(p,items):
    with Path(p).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
def restore(fn,world,schedule,plan,compact):
    m,n,ticks,cols=compact.shape
    assert world.shape==(n,8) and world.dtype==np.uint32
    assert schedule.shape==(n,6) and schedule.dtype==np.int32
    assert plan.shape==(m,3) and plan.dtype==np.int32
    assert cols==4 and compact.dtype==np.uint32
    assert all(a.flags.c_contiguous for a in (world,schedule,plan,compact))
    totals=np.empty((m,n,36),np.int32);ranges=np.empty((m,n,len(SLOTS),len(COUNTS)),np.int32)
    rc=fn(compact.ctypes.data,world.ctypes.data,schedule.ctypes.data,plan.ctypes.data,m,n,ticks,len(COUNTS),
          totals.ctypes.data,ranges.ctypes.data)
    if rc:raise RuntimeError('invalid physical receipt',rc)
    balance(totals)
    eq(totals[:,:,1],np.maximum(ranges[:,:,0,idx('net')],0))
    eq(ranges[9:,:,1],np.broadcast_to(ranges[0,:,1],ranges[9:,:,1].shape))
    eq(ranges[:,:,1,idx('survivor')],ranges[:,:,2,idx('at_risk')])
    assert (ranges[:,:,:,idx('wait')]>=ranges[:,:,:,idx('observed')]).all()
    return totals,ranges
def fixed_tables(root):
    # Re-derive each schedule from its ID using vectorized unsigned arithmetic.
    def stream(raw,time,num):
        u=np.uint64
        x=(raw+u(time)*u(0x9e3779b9)+u(num)*u(0x6c8e9cf5)).astype('u4')
        for shift,mult in ((16,2146121005),(15,2221713035)):x=(x^(x>>shift))*np.uint32(mult)
        return x^(x>>16)
    readarr=lambda name:np.load(root/'inputs'/(name+'.npy'),allow_pickle=False)
    schedule=readarr('edges')
    arms=readarr('programs');plan=readarr('forks')
    eq(plan,mapping());eq(arms[:,4],arms[:,5])
    eq(arms[:,9:],np.broadcast_to(arms[:,0:1],arms[:,9:].shape))
    assert digest(arms[:,4,:200])=='6d01eb921b029f225c27fa17dd40e92c2b8014cef8f8be29efd51597ed3b424a'
    assert digest(arms[:,[0,6,7,8,3,2,1]])=='9eb160daa4fea6859850bbebda6c06d3ef7eeeaca03a42bd76920d1d88e2e8f9'
    assert not arms[:,4:6,200:].any()
    archive=[]
    for p,name in enumerate(PANELS):
        num=np.arange(NO,dtype='u8')+(100+p)*1000000
        base=(num*2654435761+0x640db9d7).astype('u4').astype('u8')
        w=readarr(name)
        eq(base,w[:,0]);eq(w[:,1],p);eq(w[:,2],LENGTHS[p]);eq(w[:,5],0)
        eq(w[:,3],np.take([0,0,5,4],stream(base,0,400)%4)*(p!=3))
        eq(w[:,4],(p<3)*(stream(base,0,401)%2));eq(w[:,6],stream(base,0,402))
        for j in range(6):eq(schedule[p,:,j],(j+1)*192+stream(base,j+1,405)%32)
        eq(schedule[p,:,0],w[:,7])
        archive.append(w)
    return arms,plan,archive,schedule
def validate_run(root,where):
    req=root/('local.json' if where=='rtx' else 'cloud.json')
    data=read(req);remote=where!='rtx'
    directory=root/where
    if remote:
        assert sha(req)==sha(directory/'request.json')
        assert ('V2_OUTPUT '+sha(directory/'out.tgz')+' 0') in (directory/'remote.log').read_text()
    for f,h in data['files'].items():
        assert sha(root/f)==h
        if remote:assert sha(directory/f)==h
    if remote:directory=directory/'out'
    assert data['design']==sha(root/'design.json')
    receipt=read(directory/'environment.json')
    assert receipt['request']==sha(req) and data['gpu'] in receipt['device'][0]
    assert len(list(directory.glob('*.npz')))==512
    assert read(directory/'result.json')['checked']==512
    return directory
def verify(root,out):
    for m in ['frozen.sha256','SHA256SUMS']:
        if (root/m).exists():subprocess.run(['sha256sum','-c','--quiet',m],cwd=root,check=True)
    programs,cases,worlds,bounds=fixed_tables(root)
    local=validate_run(root,'rtx')
    peer=validate_run(root,'a100')
    records=local/'records'
    assert len(list(records.glob('*.zst')))==len(list(records.glob('*.receipt.npz')))==512
    index=[];groups=[];start=time.monotonic()
    with tempfile.TemporaryDirectory() as temp:
        fn=verifier(temp)
        for p,panel in enumerate(PANELS):
            m=ROWS[p];nt=4*LENGTHS[p]
            table=np.empty((m,NO,36),np.int32);sheet=np.empty((m,NO,len(SLOTS),len(COUNTS)),np.int32)
            # byte masks of one-step shadow probes, grouped by independently sampled origin
            diag=np.zeros((SEEDS,64),np.int64)
            for offset,name in blocknames(p):
                seed=offset//PER;pick=slice(offset,offset+STEP)
                fn0=name+'.npz'
                with np.load(local/fn0) as r,np.load(peer/fn0) as a:
                    assert set(r.files)==set(a.files)
                    for k in r.files:
                        if k!='seconds':
                            same(r[k],a[k],(name,k))
                    eq(r['raw_shape'],[m,STEP,nt,30])
                    eq(r['inputs'],np.stack([fingerprint(z) for z in (programs[seed,:m],cases[:m],worlds[p][pick])]))
                    compact,root_state,mask=recover(records,name,(m,STEP,nt))
                    eq(r['compact'],np.stack([fingerprint(q) for q in compact]))
                    eq(r['snap'][0],fingerprint(root_state));eq(r['instant'],fingerprint(mask))
                    eq(r['snap'][9:],np.broadcast_to(r['snap'][0],r['snap'][9:].shape))
                    eq((compact[0,:,:,0]>>27)&3,mask&3)
                    eq((compact[0,:,:,2]>>6)&3!=0,mask&4!=0)
                    assert not (mask>=64).any()
                    diag[seed]+=np.bincount(mask.ravel(),minlength=64)
                    stats,ranges=restore(fn,worlds[p][pick],bounds[p,pick],cases[:m],compact)
                    same(r['stats'],stats,(name,'offline'))
                    eq(root_state[:,0],ranges[0,:,2,idx('at_risk')]);eq(r['alive'],root_state[:,0].sum())
                    eq(root_state[:,952:956].copy().view('i4')[:,0],
                       ranges[0,:,2,idx('begin')])
                    table[:,pick]=stats;sheet[:,pick]=ranges
                    if p==0:
                        assert not ranges[15:,:,2,idx('injury')].any()
                    index.append(dict(panel=panel,first=offset,origin=seed,records=m*STEP,
                           fields=m*STEP*nt*30,compared_life_fields=stats.size,snapshot_bytes=m*STEP*SNAP,
                           moves=int(stats[:,:,3].sum()),ticks=int(stats[:,:,2].sum()),at_risk=int(r['alive']),
                           compact_sha=digest(compact),stats_sha=digest(stats),trace_root=digest(r['trace']),
                           snapshot_root=digest(r['snap']),observed_sha=digest(mask),range_sha=digest(ranges)))
                    del compact,stats,ranges,root_state,mask
                if len(index)%64==0:print('independent physical and ledger blocks',len(index),round(time.monotonic()-start,1),flush=True)
            packet(out/(panel+'.npz'),stats=table,windows=sheet,diagnostic=diag)
            groups.append(dict(panel=panel,arms=m,all_bodies=m*NO,survivors=int(table[:,:,27].sum()),
                               ticks=int(table[:,:,2].sum()),moves=int(table[:,:,3].sum()),
                               prefixes=int(sheet[0,:,2,idx('at_risk')].sum()),
                               raw=digest(table),windows=digest(sheet),masks=digest(diag)))
            del table,sheet,diag
    for path in (local,peer):
        meta=read(path/'result.json')
        for j,g in enumerate(groups):
            a=meta['panels'][j]
            assert (a['label'],a['births'],a['reached'],a['moves'])==(g['panel'],g['all_bodies'],g['prefixes'],g['moves'])
            assert a['action_fields']==g['arms']*NO*4*LENGTHS[j]*30
    csvout(out/'peer_blocks.csv',index)
    totals={k:sum(row[k] for row in index) for k in
             ['records','fields','compared_life_fields','snapshot_bytes','moves','ticks','at_risk']}
    assert totals['records']==507904 and totals['fields']==1677721600*30
    save(out/'verified.json',dict(totals=totals,groups=groups,columns=LABELS,segments=SLOTS,window_columns=COUNTS))
    print('verification complete',totals)
if __name__=='__main__':verify(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

