"""Post-hoc force and exposure measurements on 2,048 pre-existing focal lives.
No extra environment is opened. A matched-state probe reads only disposable
copies after the observation. The complete official rows must be unchanged.
"""
from pin import SRC,OUT,sha,dump
from pathlib import Path
import ctypes as ct, hashlib, json, subprocess, sys, tempfile
import numpy as np
import protocol as ref

fields="""ticks force limit_sum raw first_raw first_applied shells nearest shells_empty
    shell_work shell_compress shell_slide shell_full shell_potential
    acid_work acid_compress acid_press ruptures sweet_force sweet_n sour_force sour_n fast opened
    detached_hard detached_acid present_acid detached_close_hard detached_close_acid""".split()
regions=['unrewarded_shell','rewarded_shell','near_acid']
measures=['observations','input_norm','applied','projected','frozen','zero_positive_shell','zero_negative_acid','novelty']
fields += [k+'_'+m for k in regions for m in measures]
path=OUT/'effort_witness.json'
rawpath=OUT/'effort_witness.npy'
def copy_instrumented(directory):
    for f in ['match.hpp','base.hpp','probes.hpp','baseline.hpp','kernel.hpp','world2d.hpp','trial.cpp']:
        s=(SRC/f).read_text()
        def inject(old,addition,before=False):
            nonlocal s
            assert s.count(old)==1,old
            s=s.replace(old,(addition+'\n'+old) if before else (old+'\n'+addition))
        if f=='kernel.hpp':
            inject("namespace tide {","inline thread_local int w_raw,w_ceiling;")
            inject("p.copy=u;", "w_raw=root(s2);w_ceiling=lim;")
        if f=='world2d.hpp':
            inject("struct Patch {", """
            struct Witness{enum Index{"""+','.join(fields)+""",end};int64_t x[end];};
            inline thread_local Witness* row;
            inline thread_local Animal* focal;
            """,True)
            inject("bool sample=m.coat==0 && m.film>0 && speed<=56;", """
            if(&a==focal){
                auto p=row->x;
                if(sample){
                    p[m.kind==SHELL?Witness::sweet_n:Witness::sour_n]++;
                    p[m.kind==SHELL?Witness::sweet_force:Witness::sour_force]+=norm(u);
                }else if(m.kind==SHELL){
                    ++p[Witness::shell_work];p[Witness::shell_compress]+=compress;
                    p[Witness::shell_slide]+=slide>0||excess>0;
                    p[Witness::shell_full]+=compress>=357;
                    p[Witness::shell_potential]+=lo(173,pos(compress-184));
                }else{
                    ++p[Witness::acid_work];p[Witness::acid_compress]+=compress;
                    int delta=lo(210,pos(compress-33))-(slide*95+excess*5)/16;
                    p[Witness::acid_press]+=pos(m.wear+delta)-m.wear;
                }
            }""")
            inject("a.acid++;","if(&a==focal){++row->x[Witness::ruptures];row->x[Witness::fast]+=speed>56;}")
            inject("a.e+=HARD;a.hard++;","if(&a==focal)++row->x[Witness::opened];")
            inject("0xe8e8b13u)&65535u)<1260u){","""
            if(row){
                row->x[m.kind==SHELL?Witness::detached_hard:Witness::detached_acid]++;
                if(norm2(m.p-focal->p)<sq(265))
                    row->x[m.kind==SHELL?Witness::detached_close_hard:Witness::detached_close_acid]++;
            }""")
        if f=='trial.cpp':
            inject('using namespace tide;',"""
            static Witness table[2048][2];
            extern "C" void* extra(){return table;}""")
            inject("Animal& a=s.a[r];Pool& h=p[r];L* x=rep.x;", """
            int slot=(job.n>1)*1024+(test==Off)*512+job.seed%1000;
            assert(test==B||test==Off);focal=&a;""")
            inject('int pay[4]={};','row=nullptr;')
            inject("int book=upkeep(p[i]);","""
            int bin=-1;V axis{},check[3]{};
            if(i==r){
                row=&table[slot][t>=T/2];
                auto y=row->x;
                int stock=0,nearest=2*BOX,cutoff=sq(265);
                for(int j=0;j<s.count;j++){
                    auto &m=s.m[j]; if(m.rest||m.kind==SOFT)continue;
                    V d=m.p-a.p;
                    if(m.kind==SHELL){++stock;nearest=lo(nearest,norm(d));}else ++y[Witness::present_acid];
                    if(norm2(d)<cutoff){
                        cutoff=norm2(d);
                        axis=scale(d,1024,hi(1,norm(d)));
                        bin=m.kind==SHELL?int(a.taste>0||a.hard>0):2;
                    }
                }
                y[Witness::shells]+=stock;y[Witness::shells_empty]+=!stock;
                if(stock)y[Witness::nearest]+=nearest;
                if(bin>=0)for(int q=0;q<3;q++){
                    // Hold current state and teaching fixed, varying only stored signed gains.
                    Pool copy=h;int bill=0;
                    for(int l=0;l<copy.n;l++)if(copy.z[l].na){
                        auto &e=copy.z[l].aff; int wavelength=e.src/4;
                        if(q==1&&wavelength==s.tint[0]&&e.w>0)e.w=0;
                        if(q==2&&wavelength<3&&wavelength!=s.tint[0]&&e.w<0)e.w=0;
                    }
                    check[q]=thrust(tick(copy,job.genome[i],f,b.flow,b.e,job.cap,Fixed,bill));
                }
            }""")
            inject("u[i]=thrust(v);","""
            if(i==r){
                auto y=row->x;++y[Witness::ticks];y[Witness::force]+=norm(u[i]);
                y[Witness::limit_sum]+=w_ceiling;y[Witness::raw]+=w_raw;
                assert(w_ceiling==lo(416,352+job.genome[i].x[6]));
                if(t==0){y[Witness::first_raw]+=w_raw;y[Witness::first_applied]+=norm(u[i]);}
                if(bin>=0){
                    auto z=y+Witness::unrewarded_shell_observations+8*bin;
                    ++z[0]; z[1]+=w_raw;z[2]+=norm(u[i]);z[3]+=dot(axis,u[i])/1024;
                    for(int k=0;k<3;k++)z[4+k]+=dot(axis,check[k])/1024;
                    z[7]+=norm(u[i]-check[0]);
                    if(test==Off)for(auto v0:check)assert(norm2(v0-u[i])==0);
                }
            }""")
        (directory/f).write_text(s)

def observe(cases,expected):
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        copy_instrumented(tmp)
        libdir=ref.SRC
        try:
            ref.SRC=tmp
            lib=ref.lib_at(tmp)
        finally:ref.SRC=libdir
        lib.extra.restype=ct.c_void_p
        live=ref.experiment(lib,cases,16)
        assert live.tobytes()==expected.tobytes()
        size=2048*2*len(fields)*8
        return np.frombuffer(ct.string_at(lib.extra(),size),np.int64).reshape(2,2,512,2,-1)

def verify(write=False,retrace=False):
    # Compute the descriptive tables from per-life counters and verify independent
    # identities against the original 38,656-life ledger without opening any new panel.
    areas=['solo','pvp']
    ledger=ref.split(np.memmap(OUT/'ledger.bin',ref.REPORT,'r'))
    gather=lambda data:np.stack([data[k][[0,7]] for k in areas])
    y=gather(ledger)
    if write or retrace:
        x=observe(gather(ref.split(ref.design())).reshape(-1),y.reshape(-1))
        if write:
            with rawpath.open('xb') as f:np.save(f,x,allow_pickle=False)
        assert x.tobytes()==np.load(rawpath,allow_pickle=False).tobytes()
    x=np.load(rawpath,allow_pickle=False)
    assert x.shape==(2,2,512,2,len(fields))
    col=lambda what:x[...,fields.index(what)]
    for k,t in [('ticks','steps'),('shell_work','cracks'),('ruptures','acid'),('fast','fast'),('opened','hard'),('sour_n','sour'),('sweet_n','sweet')]:
        assert np.array_equal(col(k)[...,0],y['first_'+t])
        assert np.array_equal(col(k).sum(-1),y[t])
    assert np.array_equal(col('force').sum(-1),y['actuated'])
    limit=min(416,352+int(np.fromfile(ref.SEL/'DNA_B.bin','i1')[6]))
    assert np.array_equal(col('limit_sum'),limit*col('ticks'))
    assert np.array_equal(col('first_raw')[:,0],col('first_raw')[:,1])
    assert np.array_equal(col('first_applied')[:,0],col('first_applied')[:,1])
    assert not np.any(col('force')>col('limit_sum'))
    for b in regions:
        u=col(b+'_projected')[:,1]
        for k in measures[4:7]:
            assert np.array_equal(col(b+'_'+k)[:,1],u)
        assert not col(b+'_novelty')[:,1].any()
    assert (col('detached_hard')<=col('shells')).all()
    assert (col('detached_acid')<=col('present_acid')).all()
    summary=dict(post_hoc=True,limit=limit,radius=265,fields_per_region=measures,identical_rows=2048,columns=fields,counters_sha256=sha(rawpath),
                 ledger_subset_sha256=hashlib.sha256(y.tobytes()).hexdigest(),results={})
    for i,panel in enumerate(areas):
        summary['results'][panel]=d={}
        for j,name in enumerate(['Natural-B','Plasticity-Off']):
            d[name]=a={}
            for kind,mask in [('all',np.ones(512,bool)),('survived',y[i,j]['alive']>0)]:
                a[kind]=dict(n=int(mask.sum()))
                a[kind].update({k:z.tolist() for k,z in zip(fields,x[i,j,mask].sum(0).T,strict=True)})
    if write:dump(path,summary,True)
    assert json.loads(path.read_text())==summary
    print('Post-hoc contact and force counters match registered ledger for 2048 existing jobs')
if __name__=='__main__':verify('--write' in sys.argv,True)
