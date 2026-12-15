"""Read-only diagnostic reruns on reserved development addresses. No new selection."""
from stats import *
from pedigree import STATS,GENS
EXTRAS="base reset_w_mu reset_trace reset_mean_align_bias reset_color reset_noncolor_in reset_out reset_w reset_mu reset_color_weights reset_other_weights zero_delta reset_state zero_all permute_colors_each_tick greyscale plastic_off no_mod".split()
def compiled(folder):
    target=Path(folder)/'challenge.so'
    (Path(folder)/'fixture_controllers.hpp').write_text((SRC/'sanity.cpp').read_text().split('int main(')[0])
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-fopenmp','-shared',
        '-I'+str(SRC),'-I'+str(folder),SRC/'stress.cpp','-o',target],check=True)
    return ct.CDLL(str(target))
def challenge(lib):
    codes=np.stack(chromosomes()[:2])
    n=512
    lesion=np.zeros((len(EXTRAS),n,12),'i4')
    league=np.zeros((n,4,4,12),'i4')
    sweep=np.zeros((10,16,n,5),'i4')
    lib.controls(ptr(codes),n,ptr(lesion))
    lib.league(ptr(codes),n,ptr(league))
    lib.sweep(n,ptr(sweep))
    return dict(lesion=lesion,league=league,sweep=sweep)
def sideboards(data):
    summary={}
    for key,names in [('lesion',EXTRAS),('league',['Natural-B','Unicell-Evo','Reflex','Learning'])]:
        a=data[key] if key=='lesion' else data[key].transpose(2,0,1,3).reshape(4,-1,12)
        m=a.mean(1)
        summary[key]={name:dict(zip(STATS,line.tolist())) for name,line in zip(names,m)}
    a=data['sweep']
    x=a[...,0]
    summary['sweep']=dict(positive=int((x>0).sum()),n=x.size,mean=float(x.mean()),maximum=int(x.max()),
                          means=x.mean(2).tolist(),maxima=x.max(2).tolist(),
                          hard_max=int(a[...,3].max()),worst_mean=float(x.mean(2).max()))
    return summary
def archives():
    runs,_=read_files()
    picks=[];selection=[]
    for island,run in enumerate(runs):
        for g in [0,8,32,96,GENS-1]:
            v=run['totals'][g,0]
            for name,eligible in [('top',np.arange(len(v))),('div',np.flatnonzero(v[:,4]>0))]:
                if not len(eligible):continue
                j=int(eligible[np.argmax(v[eligible,0])])
                picks.append(run['pop'][g,0,j])
                selection.append((island,g,name,j))
    return np.array(picks).view('i1'),selection
def historic(lib):
    genes,rows=archives()
    n=64
    tests=[(0,32),(3,1),(5,32),(6,32)]
    jobs=np.zeros((len(genes),len(tests),n),JOBS)
    jobs['n']=1;jobs['mode']=2;jobs['seed']=np.arange(790000,790000+n)
    jobs['genome'][:,:,:,0]=genes[:,None,None,:]
    for j,(test,cap) in enumerate(tests):jobs[:,j]['test']=test;jobs[:,j]['cap']=cap
    raw,frames=experiment(lib,jobs.ravel(),{})
    v=raw.reshape(jobs.shape)
    table=[]
    for row,t in zip(rows,v):
        island,g,name,j=row
        entry=dict(island=island,generation=g,ranking=name,row=j)
        for z,label in zip(t,['free','clamp','isolated','homogenized']):
            for k in ['R','hard','acid','soft','hurt','motor','rent','steps','births','count','peak','formed','links','deaths','lost','enabled']:
                entry[label+'_'+k]=float(z[k].mean())
            entry[label+'_Psplit']=float((z['births']>0).mean())
        change=t['R'][0]-t['R'][1]
        entry.update(delta=float(change.mean()),better=int((change>0).sum()),worse=int((change<0).sum()))
        table.append(entry)
    return v,table
def evolution():
    runs,_=read_files()
    from pedigree import WORLDS
    table=[]
    for j,job in enumerate(runs):
        for g,t in enumerate(job['totals']):
            for i,m in enumerate(t):
                elite=int(np.argmax(m[:,0]))
                x=m/WORLDS
                k=np.argsort(-x[:,0],kind='stable')[:int(min(32,np.sum(x[:,0]>0)))]
                table.append(dict(island=j,arm=['B','U'][i],generation=g,eligible=int((x[:,0]>0).sum()),
                    R=float(x[:,0].mean()),R_top=x[elite,0],cells=x[:,6].mean(),births=x[:,4].mean(),
                    R_cutoff=float(x[k[-1],0]) if len(k) else 0.,
                    cells_parent=float(x[k,6].mean()) if len(k) else 1.,
                    births_parent=float(x[k,4].mean()) if len(k) else 0.,
                    cells_top=x[elite,6],births_top=x[elite,4],formed=x[:,7].mean(),
                    shell=x[:,3].mean(),soft=x[:,2].mean(),acid=x[:,8].mean(),rent=x[:,9].mean(),
                    division_bias=float(job['pop'][g,i].view('i1')[:,48].mean())))
    return table
def go(save=False):
    with tempfile.TemporaryDirectory() as tmp:
        got=challenge(compiled(tmp))
        historical,match=historic(lib_at(tmp))
    got['ancestral']=historical
    values=sideboards(got)
    for name,table in [('ancestors.csv',match),('selection.csv',evolution())]:
        if save:
            with (OUT/name).open('xb') as f:f.write(csv_bytes(table))
        assert (OUT/name).read_bytes()==csv_bytes(table)
    if save:
        with (OUT/'challenge.npz').open('xb') as f:np.savez_compressed(f,**got)
        dump(OUT/'challenge.json',values,True)
    with np.load(OUT/'challenge.npz',allow_pickle=False) as f:
        for k,v in got.items():assert f[k].tobytes()==v.tobytes()
    assert json.loads((OUT/'challenge.json').read_text())==values
    print('diagnostic samples',len(match),values['sweep']['positive'],flush=True)
if __name__=='__main__':go('--write' in sys.argv)
