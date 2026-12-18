"""Immutable indexing. A slice is one program, one billed size and one load."""
from guard import canonical

REFS=('CompRef','ReplayMem','LastOnly','SingleItemOnly','CopyDir','NoMem','Lin1CellRef')
HAND='HandLocalOp'
SIZES=(1,4,16,36)
LOADS=(2,8,24)
SCALE=((2,4,1),(8,16,4),(24,16,4),(24,36,16))
DEMOS=('Limited','NoDemo','Mismatch','Full_Sh','Full_In')
NEG=(0,1,2,4,8,16)
ALL=(15,16,18,20,24,32)
REF='L1_Ref'
CAP='F_cap'
PAY=('F_payback_energy','F_payback_neg','F_payback_first16','F_payback_reversal')
UNITS=(CAP,*PAY)
CRIT={REF:[10,2.856905220],CAP:[10,2.856905220],'F_payback':[6,2.680213470],'U_star':[23,3.129312921]}
B_CODES=('Hand@4','Hand@16','Hand@36','PureClone@36','CompRef','ReplayMem','NoMem')
CONDITIONS=('Sh_Lim','In_draw_Lim','Sh_NoDemo','Sh_Mismatch')
LEVELS=(1,2,4,8,16,23)
W=128
ROWS=256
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
def A_grid():
    rows=[]
    def add(program,n,m,clone=False):
        k=program in REFS
        rows.append(dict(id=len(rows),name=program,N=n,M=m,clone=int(clone),
                    program=-1 if k else 0,controller=REFS.index(program) if k else 7,
                    n_cells=1 if clone else n))
    for name in REFS:
        for m in LOADS:add(name,1,m)
    for n in SIZES:
        for m in LOADS:add(HAND,n,m)
    for m,h,l in SCALE:add(HAND,h,m,True)
    return rows

def B_grid():
    rows=[]
    for label in B_CODES:
        n=int(label.split('@')[1]) if '@' in label else 1
        k=label in REFS
        clone=int(label=='PureClone@36')
        for cond,idx in zip(CONDITIONS,range(4)):
            rows.append(dict(id=len(rows),name=label,N=n,M=24,clone=clone,program=-1 if k else 0,
                        controller=REFS.index(label) if k else 7,n_cells=1 if clone else n,
                        condition=cond,cond=idx,demo=(0,0,1,2)[idx]))
    return rows

def workload_A(selected):
    z={k:0 for k in ('main_demos','main_tests','clone_demos','clone_tests','main_logical_rows',
                     'clone_logical_rows','demonstration_ticks','query_ticks','cell_ticks')}
    for i in selected:
        m=i['M']
        p='clone' if i['clone'] else 'main'
        d=ROWS*(1 if i['clone'] else 5)
        q=ROWS*len(branches(m,i['clone']))
        z[p+'_demos']+=d
        z[p+'_tests']+=q
        z[p+'_logical_rows']+=ROWS*len(logical(m,i['clone']))
        z['demonstration_ticks']+=d*age(m)
        z['query_ticks']+=q*48
        z['cell_ticks']+=(d*age(m)+q*48)*i['n_cells']
    z['nominal_ticks']=z['demonstration_ticks']+z['query_ticks']
    z['slices']=len(selected)
    return z

def workload(items):
    a=workload_A(items['A'])
    h=len(items['B'])*ROWS
    b=dict(slices=len(items['B']),histories=h,demonstration_ticks=876*h,
        query_ticks=23*48*h,transition_ticks=23*2*h,nominal_ticks=2026*h)
    return dict(A=a,B=b,nominal_ticks=a['nominal_ticks']+b['nominal_ticks'])

def full():
    return dict(A=A_grid(),B=B_grid())
def selection(won):
    assert set(won)<=set(UNITS) and (PAY[3] not in won or PAY[0] in won)
    a=[v for v in A_grid() if v['name'] in REFS or CAP in won]
    pairs=set()
    if any(u in won for u in PAY):
        pairs.update((name,'Sh_Lim') for name in ('Hand@36','Hand@16'))
    if PAY[0] in won:
        pairs.update(('Hand@36',s) for s in CONDITIONS)
        pairs.update([('Hand@16','In_draw_Lim'),('PureClone@36','Sh_Lim')])
    b=[v for v in B_grid() if set(won)==set(UNITS) or (v['name'],v['condition']) in pairs]
    grid=dict(A=a,B=b)
    return dict(mode='selected' if won else 'anchor_only',locked_units=[u for u in UNITS if u in won],
                slices=grid,work=workload(grid),families=CRIT)

def layout():
    g=full()
    work=workload(g)
    a=work['A']
    assert (a['main_demos'],a['main_tests'],a['clone_demos'],a['clone_tests'],a['nominal_ticks'])==(
        42240,185856,1024,3328,27368448)
    assert a['main_logical_rows']==11*256*87
    assert work['B']['histories']==7168 and work['B']['nominal_ticks']==14522368
    assert work['nominal_ticks']==41890816 and selection(UNITS)['slices']==g
    return canonical(dict(grid=g,work=work,A_demos=DEMOS,B_conditions=CONDITIONS,
             references=REFS,units=UNITS,critical=CRIT,negative_grid=NEG,all_grid=ALL,df=127,
             mapping={str(m):dict(branches=branches(m),logical=logical(m),clone_tests=branches(m,True),
                        clone_logical=logical(m,True)) for m in LOADS},
             branch_columns=['demo','query_0_seen','label_1_shared_minus1_opposite_0_independent'],
             logical_columns=['comparison','environment','query','physical_slots'],
             in_draw='A index 0 if match_in, 1 otherwise when two slots. RB takes the arithmetic mean. B follows a single predetermined sequence.',
             locks='L1 always takes its complete seven-reference panel. F_cap adds the complete capacity panel. '
                   'Any B unit requires both shared 36/16 histories. Energy adds the other three 36 conditions, '
                   '16 independent and same-fee clone. All units pass: full grid. No screening of accompanying rows.'))
