"""Immutable indexing. A slice is one program, one billed size and one load."""
from guard import canonical

REFS=('CompRef','ReplayMem','LastOnly','SingleItemOnly','CopyDir','NoMem','Lin1CellRef')
HAND='HandLocalOp'
SH='Auto-Shared'
IN='Auto-Indep'
RAND='RandInit'
AUTO=(SH,IN,RAND)
SIZES=(1,4,16,36)
LOADS=(2,8,24)
SCALE=((2,4,1),(8,16,4),(24,16,4),(24,36,16))
COMP=((4,2),(16,8),(36,24))
DEMOS=('Limited','NoDemo','Mismatch','Full_Sh','Full_In')
NEG=(0,1,2,4,8,16)
ALL=(15,16,18,20,24,32)
CRIT=dict(L1_Ref=[10,2.856905220],F_hand=[10,2.856905220],
          F_auto_comp=[9,2.821115106],F_auto_scale=[8,2.780714668])
def comp_key(n,m):return f'F_auto_comp:N{n}:M{m}'
def scale_key(m,h,l):return f'F_auto_scale:M{m}:N{h}-{l}'
UNITS=['F_hand']+[comp_key(*key) for key in COMP]+[scale_key(*key) for key in SCALE]
def num_u(m):return 1 if m in (2,4) else 4
def age(m):return 36*m+12
def branches(m,clone=False):
    # (demo index, query index (0=seen), sign relative to Sh, 0=actual independent)
    un=range(1,num_u(m)+1)
    if clone:return [(0,q,1) for q in un]
    return ([(0,0,1)]+[(d,q,s) for d in (0,1) for q in un for s in (1,-1)]
            +[(d,q,int(d!=4)) for d in (2,3,4) for q in un])
def logical(m,clone=False):
    # Explicit logical-to-physical map. In_draw chooses the first or second slot by match_in.
    order=branches(m,clone)
    mapped=[]
    for q in range(1,num_u(m)+1):
        if clone:
            mapped.append(['Limited','Sh',q,[q-1]])
            continue
        for d in (0,1):
            a,b=(order.index((d,q,s)) for s in (1,-1))
            for env,idx in [('Sh',[a]),('In_RB',[a,b]),('In_draw',[a,b])]:
                mapped.append([DEMOS[d],env,q,idx])
        for d in (2,3,4):
            mapped.append([DEMOS[d],'In_draw' if d==4 else 'Sh',q,[order.index((d,q,int(d!=4)))]])
    if not clone:
        for e in ('Sh','In_draw'):mapped.append(['Seen',e,0,[0]])
    return mapped
def programs():
    return [(HAND,0)]+[(a,c) for a in AUTO for c in range(6)]
def grid():
    res=[]
    def add(name,c,n,m,clone):
        idx=-1 if name in REFS else programs().index((name,c))
        res.append(dict(id=len(res),name=name,cluster=c,N=n,M=m,clone=int(clone),
                        program=idx,controller=REFS.index(name) if idx<0 else 7,
                        n_cells=1 if clone else n))
    for name in REFS:
        for m in LOADS:add(name,0,1,m,False)
    for name,c in programs():
        for n in SIZES:
            for m in LOADS:add(name,c,n,m,False)
    for name,c in programs()[:7]:
        for m,h,l in SCALE:add(name,c,h,m,True)
    return res

def workload(selected):
    z={k:0 for k in ('main_demos','main_tests','clone_demos','clone_tests','main_logical_rows',
                     'clone_logical_rows','demonstration_ticks','query_ticks','cell_ticks')}
    for i in selected:
        m=i['M']
        p='clone' if i['clone'] else 'main'
        d=128*(1 if i['clone'] else 5)
        q=128*len(branches(m,i['clone']))
        z[p+'_demos']+=d
        z[p+'_tests']+=q
        z[p+'_logical_rows']+=128*len(logical(m,i['clone']))
        z['demonstration_ticks']+=d*age(m)
        z['query_ticks']+=q*48
        z['cell_ticks']+=(d*age(m)+q*48)*i['n_cells']
    z['nominal_ticks']=z['demonstration_ticks']+z['query_ticks']
    z['slices']=len(selected)
    return z

def selection(won):
    """All seven references. Only eligible complete units may be confirmed."""
    assert set(won)<=set(UNITS)
    active=any(x!='F_hand' for x in won)
    need=set()
    def take(name,n,m,clone=0):need.add((name,n,m,clone))
    for name in REFS:
        for m in LOADS:take(name,1,m)
    if 'F_hand' in won or not active:
        for m,h,l in SCALE:
            take(HAND,h,m)
            take(HAND,l,m)
            take(HAND,h,m,1)
    for n,m in COMP:
        if comp_key(n,m) in won:
            take(SH,n,m)
            take(IN,n,m)
            take(SH,n,m,1)
    for m,h,l in SCALE:
        if scale_key(m,h,l) in won:
            for n in (h,l):
                take(SH,n,m)
                take(IN,n,m)
            take(SH,h,m,1)
    chosen=[z for z in grid() if (z['name'],z['N'],z['M'],z['clone']) in need]
    assert need=={(z['name'],z['N'],z['M'],z['clone']) for z in chosen}
    return dict(mode='selected' if active else 'anchor_only',locked_units=[x for x in UNITS if x in won],
                slices=chosen,work=workload(chosen),families=CRIT)

def layout():
    work=workload(grid())
    assert (work['main_demos'],work['main_tests'],work['clone_demos'],work['clone_tests'],work['nominal_ticks'])==(
        159360,701184,3584,11648,103060992)
    assert work['main_logical_rows']==83*128*87
    return canonical(dict(grid=grid(),work=work,programs=programs(),demonstrations=DEMOS,
             references=REFS,units=UNITS,critical=CRIT,negative_grid=NEG,all_grid=ALL,df=127,
             mapping={str(m):dict(branches=branches(m),logical=logical(m),clone_tests=branches(m,True),
                        clone_logical=logical(m,True)) for m in LOADS},
             branch_columns=['demo','query_0_seen','label_1_shared_minus1_opposite_0_independent'],
             logical_columns=['comparison','environment','query','physical_slots'],
             in_draw='index 0 if match_in, 1 otherwise when two slots; RB always takes their arithmetic mean'))
