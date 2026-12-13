"""D122 analysis. Ten and only ten directional claims, all registered before D119."""
from review122 import *
ARMS=(1,2,3,4,5,9,10,11,12)
TESTS=tuple('vs_'+NAMES[i] for i in ARMS)+('avoided_injury',)
ARMS_COMMON=15
def primary(amount,damage,scale):
    assert amount.shape==damage.shape==(16,15) and amount.dtype==damage.dtype==np.int64
    parts=[amount[:,0]-amount[:,i] for i in ARMS]+[damage[:,9]-damage[:,0]]
    r=np.stack(parts,axis=1)
    actual=r.sum(0)
    assert np.max(np.abs(r))<2**51
    flips=1-2*((np.arange(65536,dtype=np.int64)[:,None]>>np.arange(16))&1)
    all_values=flips@r
    above=(all_values>=actual).sum(0)
    draw=np.random.default_rng(122013).integers(0,16,size=(100000,16))
    # Same paired resample for the ten columns. Work in integer numerator ticks until the last division.
    boot=np.stack([col[draw].sum(axis=1) for col in r.T],axis=1)
    denom=16*scale
    center=actual/denom
    lower,upper=np.quantile(boot,[0.005,0.995],axis=0,method='linear')/denom
    tests=[]
    for j,name in enumerate(TESTS):
        prob=float(above[j]/65536)
        adjust=min(1.,10*prob)
        tests.append(dict(name=name,measure='injury' if j==9 else 'R',ref=NAMES[9] if j==9 else NAMES[ARMS[j]],
                      difference=float(center[j]),lower=float(lower[j]),upper=float(upper[j]),
                      wins=int((r[:,j]>0).sum()),ties=int((r[:,j]==0).sum()),tail=int(above[j]),
                      p=prob,p_adjusted=adjust,passed=bool(center[j]>0 and lower[j]>0 and adjust<=.05)))
    return r,tests,dict(resampled=digest(draw),totals=digest(boot),divisor=denom)
def per_arm(blocks):
    # arm, world, statistic -> independent origin, arm, statistic
    q=np.zeros((SEEDS,ARMS_COMMON,36),np.int64)
    for a in blocks:
        q+=a[:ARMS_COMMON].reshape(ARMS_COMMON,SEEDS,PER,36).sum(2,dtype=np.int64).swapaxes(0,1)
    return q
def fraction(x,y):return float(x/y) if y else None
def describe(panel,label,gross,w):
    n=len(gross);z=gross.sum(0,dtype='i8')
    b=w.sum(0,dtype='i8');fee=n*64
    assert z[3]==b[idx('moves')] and z[27]==b[idx('survivor')] and z[0]-n*32768==b[idx('net')]
    return dict(panel=panel,arm=label,n=n,R=z[1]/fee,energy=z[0]/fee,net=(z[0]-n*32768)/fee,
               survivors=int(z[27]),survival=z[27]/n,reproductive=np.mean(gross[:,1]>0),
               died_maintenance=int((gross[:,26]==1).sum()),died_plan=int((gross[:,26]==2).sum()),
               died_motion=int((gross[:,26]==3).sum()),died_injury=int((gross[:,26]==4).sum()),
               motions=z[3]/n,contact=z[23]/n,food=z[8]/fee,damage=z[9]/fee,
               injury_per_1k_contacts=fraction(z[11]*1000,z[23]),energy_lost_per_contact=fraction(z[9],64*z[23]),
               severe=int(z[34]),base=z[4]/fee,maintenance=z[5]/fee,preview_cost=z[6]/fee,motion_cost=z[7]/fee,
               active=fraction(z[21],z[2]),occupied=fraction(z[22],z[2]),
               births=z[17]/n,branches=z[29]/n,retired=z[32]/n,evict=z[16]/n,sleeps=z[14]/n,wakes=z[15]/n,
               forecast_updates=int(z[18]),gap_updates=int(z[19]),committed=int(z[30]),correct=int(z[31]),
               forecast_match=fraction(z[31],z[30]),shared=int(z[20]),paid=int(z[12]),veto=int(z[13]),
               known=int(b[idx('known')]),veto_known=int(b[idx('knownveto')]),veto_danger=int(b[idx('dangerveto')]),
               front=b[idx('front')]/n,back=b[idx('back')]/n,
               ever_back=np.mean(w[:,idx('back')]>0),mean_first_back_observed=b[idx('observed')]/n,
               new_pair=int(b[idx('pairs_fresh')]),new_harm=int(b[idx('fresh_harm')]),
               parallel_pair=int(b[idx('pairs_parallel')]),parallel_harm=int(b[idx('parallel_harm')]),
               parallel_harm_rate=fraction(b[idx('parallel_harm')],b[idx('pairs_parallel')]),
               old_pair=int(b[idx('pairs_awake')]),old_harm=int(b[idx('awake_harm')]))
def segment(panel,label,name,w,duration):
    n=len(w)
    s=w.sum(0,dtype=np.int64)
    col=lambda k:int(s[idx(k)])
    alive=col('at_risk');total=n*64
    return dict(panel=panel,arm=label,window=name,n=n,at_risk=alive,end_alive=col('survivor'),
           survive=col('survivor')/n,hit_worlds=int(np.sum(w[:,idx('back')]>0)),
           second_and_alive=int(np.sum((w[:,idx('back')]>0)&(w[:,idx('survivor')]>0))),
           wait128=col('wait')/n if duration==128 else None,wait_raw=col('observed')/n if duration==128 else None,
           net_per_birth=col('net')/total,net_per_attempt=col('net')/(total*128) if duration==128 else None,
           net_per_entered=fraction(col('net'),64*alive),real_steps=col('moves'),
           attempts_with_pay=col('contact'),front=col('front'),back=col('back'),
           food=col('food')/total,injury=col('injury')/total,
           injured=col('hits'),severe=col('heavy'),per_1k=fraction(1000*col('hits'),col('contact')),
           preview=col('plans'),reject=col('veto'),veto_known=col('knownveto'),veto_risk=col('dangerveto'),
           preview_per_entered=fraction(col('plans'),alive),
           maintain_per_entered=fraction(col('upkeep'),64*alive),
           compute_per_entered=fraction(col('think'),64*alive),
           active_per_tick=fraction(col('active'),col('ticks')),parents_per_tick=fraction(col('parent'),col('ticks')),
           occupancy_per_tick=fraction(col('occupied'),col('ticks')),
           maintenance_per_tick=fraction(col('upkeep'),64*col('ticks')),
           growth_per_entered=fraction(col('init'),alive),sleep_per_entered=fraction(col('sleep'),alive),
           woken_per_entered=fraction(col('wake'),alive),new_siblings=col('branch'),
           first_move_per_entered=fraction(col('draws'),alive),
           expired=int(n-col('survivor')))
def accounting(panel,gross):
    s=gross.astype(np.int64)
    parts=np.stack([s[:,:,8],-s[:,:,9],-s[:,:,4],-s[:,:,5],-s[:,:,6],-s[:,:,7]],axis=-1)
    margin=parts.sum(-1)
    eq(margin,s[:,:,0]-32768)
    debit=np.maximum(0,-margin)
    full=np.concatenate((parts,debit[:,:,None],s[:,:,1:2]),-1)
    eq(full[:,:,:-1].sum(-1),s[:,:,1])
    totals=full.sum(1)
    columns=('food','avoided_damage','saved_life','saved_maintenance','saved_preview','saved_motion','floor','net_R')
    result=[]
    for j in range(1,len(gross)):
        delta=totals[0]-totals[j]
        assert delta[-1]==sum(delta[:-1])
        result.append(dict(panel=panel,ref=NAMES[j],**{k:v/(gross.shape[1]*64) for k,v in zip(columns,delta)}))
    return result
def mechanism_rows(panel,code):
    x=np.arange(64)
    rows=[]
    for i in [*range(16),-1]:
        n=code[i] if i!=-1 else code.sum(0)
        count=lambda mask:int(n[mask].sum())
        row=dict(panel=panel,origin=i,paid=count(x&1!=0),known=count(x&4!=0),veto=count(x&2!=0),
                 veto_known=count(x&6==6))
        for name,power in [('next',8),('danger',16),('meal',32)]:
            row[name+'_drops_veto']=count((x&power!=0)&(x&2!=0))
            row[name+'_adds_veto']=count((x&power!=0)&(x&2==0))
            row[name+'_total']=count(x&power!=0)
        rows.append(row)
    return rows
def analyze(folder,out):
    allrows=[];pieces=[];factors=[];interval=[];evidence=[];origins=[]
    allstats=[];full=[];hist=[]
    def panel_tables(label,stats,w,bins):
        pieces.extend(accounting(label,stats))
        entries=mechanism_rows(label,bins)
        evidence.extend(entries)
        for j in range(len(stats)):
            row=describe(label,NAMES[j],stats[j],w[j])
            if j==0:
                for h in ('paid','veto','known','veto_known'):assert row[h]==entries[-1][h]
            allrows.append(row)
        n=stats.shape[1]
        if label=='main':
            frame=per_arm(allstats)
        else:
            frame=stats.reshape(len(stats),16,PER,36).sum(axis=2,dtype=np.int64).swapaxes(0,1)
        for i,block in enumerate(frame):
            for j,row in enumerate(block):
                origins.append(dict(panel=label,origin=i,arm=NAMES[j],n=n//16,R_ticks=int(row[1]),
                          damage_ticks=int(row[9]),survivors=int(row[27]),moves=int(row[3]),R=row[1]*16/(n*64)))
            a,b,c,d=block[[0,6,7,8],1]*16/(n*64)
            factors.append(dict(panel=label,origin=i,new_world=(a+b-c-d)/2,
                oscillation=(a-b+c-d)/2,interaction=a-b-c+d,broad_repeat=a-c,broad_fixed=a-b))
    for j,panel in enumerate(PANELS):
        with np.load(folder/(panel+'.npz'),allow_pickle=False) as data:
            stats=data['stats'];w=data['windows'];bins=data['diagnostic']
        assert stats.shape==(ROWS[j],NO,36) and w.shape==(ROWS[j],NO,12,len(COUNTS))
        items=6+(6 if j==1 else 1 if j==3 else 2)
        for i in range(ROWS[j]):
            for k,name in enumerate(SLOTS[:items]):
                z=w[i,:,k]
                interval.append(segment(panel,NAMES[i],name,z,128 if k>=3 else 0))
        panel_tables(panel,stats,w[:,:,0],bins)
        if j!=3:
            allstats.append(stats[:15].copy());full.append(w[:15,:,0].copy());hist.append(bins)
        del w,z
    panel_tables('main',np.concatenate(allstats,axis=1),np.concatenate(full,axis=1),np.stack(hist).sum(0))
    for name,data in [('profiles',allrows),('windows',interval),('budget',pieces),('origin',origins),
                      ('axes',factors),('prediction',evidence)]:
        csvout(out/(name+'.csv'),data)
    bulk=per_arm(allstats)
    vectors,findings,receipt=primary(bulk[:,:,1],bulk[:,:,9],3*PER*64)
    csvout(out/'tests.csv',findings)
    csvout(out/'numerators.csv',[dict(seed=i,**dict(zip(TESTS,row))) for i,row in enumerate(vectors)])
    final=dict(tests=findings,counts=dict(primary=sum(int(h['passed']) for h in findings),
                       comparison=sum(int(h['passed']) for h in findings[:5]),
                       benefit=sum(int(h['passed']) for h in findings[5:9]),damage=findings[-1]['passed']),
               receipt=receipt)
    save(out/'verdict.json',final)
    print('paired ten endpoints',final['counts'],flush=True)
if __name__=='__main__':analyze(Path(sys.argv[1]),Path(sys.argv[2]))
