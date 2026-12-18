#pragma once
#include "trial.hpp"
#include "parity.hpp"
namespace demo42 {
inline void read_constructed(local::Program (&d)[4]){
    FILE* f=std::fopen("constructed.bin","rb");REQUIRE(f);
    {REQUIRE(std::fread(d,sizeof(d),1,f)==1);REQUIRE(std::fgetc(f)==EOF);}std::fclose(f);
}
inline void unit_derivation(const local::Program (&d)[4]){
    diag42::locate("derivation");
    using namespace local;
    // [cap=1, x-preference, y-preference] on exact dyadic stimuli.
    for(int j=0;j<3;j++){
        Network op;op.load(d[j]);
        for(int i=-2;i<=2;i++)for(int k=-2;k<=2;k++){
            diag42::here.variant=j;diag42::here.tick=5*(i+2)+k+2;
            float u=.5f*i,v=.5f*k;
            Tissue t{};t.start(123);Meter meters{};int bill;
            auto pulse=[&](bool left,bool right,float f){
                Readout a{};Vec y[4]={};
                y[2].v[0]=float(left);y[0].v[0]=float(right);
                t.update(op,y,0,f,BIRTH,j?16:1,false,bill,meters,&a);
                return a;
            };
            pulse(false,false,0);
            {REQUIRE(t.n==(j?2:1));REQUIRE(bill==(j?16:0));}
            if(j)REQUIRE(t.z[0].rect.width(j-1)==0.5);
            pulse(true,false,0);pulse(false,false,u);
            Tissue saved{};saved.copy(t);
            auto a=pulse(true,true,0);
            {REQUIRE(a.A[2]==u);REQUIRE(a.A[0]==(j==1?0:u));}
            t.copy(saved);pulse(false,true,0);pulse(false,false,v);
            a=pulse(true,true,0);
            {REQUIRE(a.A[2]==(j==1?u:v));REQUIRE(a.A[0]==v);REQUIRE(t.n==(j?2:1));}
        }
    }
    Network op;op.load(d[3]);
    Tissue a{};a.start(456);int bill=0;Meter meters{};
    Vec y[4]={};y[0].v[0]=1;y[2].v[0]=1;
    // Exact affordability boundary, then split the right hand tile while
    // leaving the left hand neighbor and all sampled inputs fixed.
    a.divide(0,0,16,bill,meters);{REQUIRE(!bill);REQUIRE(a.n==1);}
    a.divide(0,0,17,bill,meters);a.graph();{REQUIRE(a.n==2);REQUIRE(bill==16);}
    a.z[0].x.v[0]=1;a.z[0].x.v[1]=-.5f;
    a.z[1].x.v[1]=.75f;
    Tissue b{};b.copy(a);b.divide(1,1,BIRTH,bill,meters);b.graph();
    {REQUIRE(b.n==3);REQUIRE(b.inner==6);REQUIRE(b.outer==7);}
    // Use nonzero internal neighbor contributions as well as exterior output.
    Program pert=d[3];pert.q[0*22+9]=8;pert.q[176+2*9]=5;
    op.load(pert);
    Readout ax{},bx{};
    a.update(op,y,.5f,.25f,BIRTH,16,true,bill,meters,&ax);
    b.update(op,y,.5f,.25f,BIRTH,16,true,bill,meters,&bx);
    {REQUIRE(eq(ax,bx));REQUIRE(eq(a.z[0].x,b.z[0].x));REQUIRE(a.z[0].x.v[2]!=0.f);}
    // Balanced grids, real segment charges, and a scalar transcription
    // independent of the vectorized affine loops.
    op.load(d[3]);a.start(721);meters={};
    for(int i=0;i<8;i++){
        a.update(op,y,0,0,BIRTH,256,false,bill,meters);
        REQUIRE(a.n==(2<<i));
        if(i&1){
            int k=1<<((i+1)/2);
            {REQUIRE(a.outer==4*k);REQUIRE(a.inner==4*k*(k-1));}
        }
    }
    {REQUIRE(meters.split==2550);REQUIRE(meters.axon==a.inner);REQUIRE(meters.terminal==2*(a.outer-4));}
    Program z{};U rng=mix(0x44e30000u);
    for(auto& w:z.q)w=int(roll(rng)%256)-128;
    op.load(z);
    for(int q=0;q<4;q++)for(int wall=0;wall<2;wall++){
        Vec x{},v{};float t[21]={};
        for(int j=0;j<16;j++)t[j]=float(int(roll(rng)%2001)-1000)/1000;
        std::memcpy(x.v,t,32);std::memcpy(v.v,t+8,32);
        t[16+(q&1)]=q<2?1:-1;t[18]=wall;t[19]=.611f;t[20]=-.002f;
        auto out=op.eval(op.self(x),v,q,wall,t[19],t[20]);
        float h[8]={};
        for(int i=0;i<8;i++){
            for(int j=0;j<21;j++)h[i]+=t[j]*(float(z.q[22*i+j])/16);
            h[i]=std::max(0.f,h[i]+float(z.q[22*i+21])/16);
        }
        for(int i=0;i<10;i++){
            float sum=0;
            for(int j=0;j<8;j++)sum+=h[j]*(float(z.q[176+i*9+j])/16);
            sum+=float(z.q[176+i*9+8])/16;
            REQUIRE(sum==out.v[i]);
        }
    }
}
struct Fixture {Run run;Probe probes[6];Trace trace;};
inline void full_fixture(Fixture& result,int j,const local::Program& p){
    diag42::here.phase="preflight";diag42::identify(22,0,j,j%5);
    auto heap=std::make_unique<Work>();Work& w=*heap;
    Setup& e=w.env;e.init(j,285712640,285843712,16,w.native);
    e.born.eye=e.born.limb=0;
    e.receptor.init(e.rec,e.born,e.perm_r,e.target,false,1000);
    local::Network op;op.load(p);
    w.birth.tissue.start(e.salt);
    auto& r=result.run;
    metadata(r,e,j,22,j%5);
    Trial tr{Trained,16,nullptr,&e,false,{},&op};
    Output o{r,result.probes,result.trace,nullptr};
    demonstration(w,tr,o);recipient(w,tr,o);
    {REQUIRE(r.demo_alive);REQUIRE(r.n_probes>0);}
}
inline void unit_workers(const local::Program (&d)[4]){
    std::vector<Fixture> a(16),b(16);
    for(int j=0;j<16;j++)full_fixture(a[j],j,d[j%4]);
    #pragma omp parallel for schedule(static,1)
    for(int j=0;j<16;j++){
        REQUIRE(omp_get_num_threads()==16);
        full_fixture(b[j],j,d[j%4]);
    }
    for(int j=0;j<16;j++)REQUIRE(eq(a[j],b[j]));
}
inline void unit_isolation(Work& w,const local::Program& p){
    diag42::identify(-1,-1,0,-1);diag42::locate("probe-isolation");
    local::Network net;net.load(p);Setup& e=w.env;
    auto& a=w.live;auto& b=w.probe;
    Trial tr{Trained,16,nullptr,&e,false,{},&net};
    a.ag.tissue.start(e.salt);reset(a,e.receptor.s,Trained);
    for(int t=0;t<7;t++)step(a,tr,t,false,0);
    REQUIRE(a.ag.tissue.n==16);
    copy_agent(b.ag,a.ag,Trained);snapshot(w.guard,a,Trained);
    auto reverse=e.receptor.s;
    for(int& v:reverse.eps)v=-v;
    reset(a,e.receptor.s,Trained);reset(b,reverse,Trained);
    {REQUIRE(a.ag.tissue.same(w.guard.ag.tissue));REQUIRE(b.ag.tissue.same(a.ag.tissue));}
    for(int k=0;k<6;k++){
        {REQUIRE(a.scene.eps[k]==-b.scene.eps[k]);REQUIRE(a.scene.eps[k]);}
        a.scene.eps[k]=b.scene.eps[k]=0;
    }
    for(int t=0;t<80;t++){
        auto ma=step(a,tr,t,true,-1),mb=step(b,tr,t,true,-1);
        {REQUIRE(eq(ma,mb));REQUIRE(!ma.chem);}
        same_state(a,b,Trained);
        REQUIRE(a.ag.tissue.same(w.guard.ag.tissue,true));
    }
}
inline void unit_balance(Work& w){
    diag42::identify(-1,-1,0,-1);diag42::locate("permutation-balance");
    int rel[4]={},targets[3]={},hits=0;
    for(int j=0;j<128;j++){
        Setup& e=w.env;e.init(j,285712640,285843712,16,w.native);
        int t=e.target,r=j%4;
        int d=e.perm_r[t];int slot=0;
        while(slot<3&&e.perm_s[(t+slot)%3]!=d)slot++;
        {REQUIRE(slot==r);REQUIRE((slot<3||d==e.perm_s[3]));}
        targets[t]++;rel[r]++;hits+=d==e.perm_s[0];
    }
    for(int n:rel)REQUIRE(n==32);
    {REQUIRE(targets[0]==44);REQUIRE(targets[1]==44);REQUIRE(targets[2]==40);REQUIRE(hits==32);}
}
} // namespace demo42

