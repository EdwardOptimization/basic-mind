#pragma once
#include "trial.hpp"
namespace demo42::teacher {
using local::Tissue;
using local::Meter;
using local::Vec;
struct Book {
    int32_t n,outer,inner,stock,flow,frac_in,bill,build,frac_out,energy,income,loss,motor,hurt,px,py;
    float e,f;
};
struct Map {
    int32_t w,src,rec,salt,perm_s[4],perm_r[4],order[3],target,mass,drag,ds,da,eye,limb;
    Vec demo[4][96][4];
    Book book[2][4][96];
    Vec rec_eye[16][4];
    int32_t drift[16][5];
};
static_assert(sizeof(Book)==72 && sizeof(Map)==22*4+4*96*4*32+2*4*96*72+16*4*32+16*5*4);
inline void write_file(const char* path,const void* ptr,size_t count){
    FILE* f=std::fopen(path,"wbx");REQUIRE(f);
    EXACT("teacher.bytes",std::fwrite(ptr,1,count,f),count);REQUIRE(!std::fclose(f));
}
inline void pub(Lagoon& s,Transit& pipe,int t,Vec* out){
    Sense f{};Patch film{};auto& a=s.a[0];
    see(s,0,film,f);
    const Sense& raw=afferent(pipe,f,a,t);
    if(t<a.ds)REQUIRE(eq(raw,Sense{}));
    for(int q=0;q<4;q++)for(int j=0;j<8;j++)
        out[q].v[j]=channel(raw,(j+2*(j>=6))*64+16*q,nullptr)/4096.0f;
}
constexpr int Outer[]={4,6,8,12,16},Inner[]={0,2,8,20,48},Fee[]={0,16,46,106,222};
inline void regular(Tissue& p,int index,const Meter& m){
    EXACT("regular.cells",p.n,1<<index);
    EXACT("regular.outer",p.outer,Outer[index]);
    EXACT("regular.inner",p.inner,Inner[index]);
    EXACT("regular.split",m.split,10*(p.n-1));
    EXACT("regular.axon",m.axon,p.inner);
    EXACT("regular.terminal",m.terminal,2*(p.outer-4));
    EXACT("regular.construction",m.split+m.axon+m.terminal,Fee[index]);
    EXACT("regular.geom",m.geom,0);
}
inline void duplicate_cells(Tissue& p,int t,int stock,int& bill,Meter& m){
    const int n=p.n;
    for(int i=0;i<n;i++)p.divide(i,t&1,stock,bill,m);
    std::sort(p.z,p.z+p.n,[](const local::Tile& a,const local::Tile& b){return a.rect<b.rect;});
    p.graph();regular(p,t+1,m);
}
inline void collect(Map& d,Work& work,int w,int src,int rec){
    auto& e=work.env;e.init(w,src,rec,16,work.native);const auto& born=e.born;
    d.w=w;d.src=e.src;d.rec=e.rec;d.salt=e.salt;
    std::copy_n(e.perm_s,4,d.perm_s);std::copy_n(e.perm_r,4,d.perm_r);std::copy_n(e.order,3,d.order);
    d.target=e.target;d.mass=born.mass;d.drag=born.drag;d.ds=born.ds;d.da=born.da;d.eye=born.eye;d.limb=born.limb;
    EXACT("teacher.limb",born.limb,born.eye);
    for(int rule=0;rule<4;rule++)for(int mode=0;mode<2;mode++){
        diag42::identify(-10-mode,-1,w,rule);
        auto& arm=work.source;
        arm.init(e.src,born,e.perm_s,rule==3?0:rule,rule==3);
        Lagoon& s=arm.s;auto& a=s.a[0];Transit pipe{};
        Tissue& p=work.live.ag.tissue;p.start(e.salt);Meter m{};
        for(int t=0;t<96;t++){
            diag42::locate("teacher_demo",t);
            REQUIRE(a.e>0);regular(p,mode?std::min(t,4):0,m);
            Vec samples[4];pub(s,pipe,t,samples);
            if(mode)REQUIRE(eq(samples,d.demo[rule][t]));
            else std::memcpy(d.demo[rule][t],samples,sizeof(samples));
            const V own=efferent(pipe,thrust(Motor{}),a,t);EXACT("teacher.zero",norm2(own),0);
            int dir=e.perm_s[rule==3?t/32:e.order[t/32]];
            V u=guide(centre(s,24),a.p,a.v,dir,t);
            auto& r=d.book[mode][rule][t];
            r.n=p.n;r.outer=p.outer;r.inner=p.inner;r.stock=a.e;r.flow=a.flow;r.frac_in=p.frac;
            r.e=local::clip(a.e/41000.0f-1.0f);r.f=local::clip(a.flow/2048.0f);
            const int cost=p.frac+p.n+9*p.outer+4*p.inner;
            int bill=cost/2048;p.frac=cost%2048;m.maint+=bill;
            if(mode&&t<4)duplicate_cells(p,t,a.e,bill,m);
            r.bill=bill;r.build=bill-cost/2048;r.frac_out=p.frac;
            advance_closed(s,u,bill);
            r.energy=a.e;r.income=a.income;r.loss=a.loss;r.motor=a.motor;r.hurt=a.hurt;r.px=a.p.x;r.py=a.p.y;
            EXACT("teacher.rent",a.rent,m.maint+m.split+m.axon+m.terminal);
            REQUIRE(a.e>0);
        }
    }
    Transit pipe{};auto& s=work.source.s;duplicate(s,e.receptor.s);auto& a=s.a[0];
    for(int t=0;t<16;t++){
        diag42::locate("teacher_rec_drift",t);pub(s,pipe,t,d.rec_eye[t]);
        V u=efferent(pipe,thrust(Motor{}),a,t);REQUIRE(!norm2(u));advance_closed(s,u,0);
        EXACT("teacher.center",boxof(s,a.p),24);
        EXACT("teacher.no_draw",a.absorbed,0);
        auto& r=d.drift[t];r[0]=a.p.x;r[1]=a.p.y;r[2]=a.e;r[3]=a.flow;r[4]=a.motor;
    }
}
struct Comparison {
    float x[16][8],A[4],g[16];
    float native_A[4];
    int32_t native_n,static_n,native_x,native_y,static_x,static_y;
};
static_assert(sizeof(Comparison)==158*4);
inline void fixtures(){
    // No train, dev or fresh map is constructed by this function.
    constexpr int old_s=285712640,old_r=285843712;
    std::vector<Map> data(2);auto heap=std::make_unique<Work>();Work& work=*heap;
    local::Program q{};U key=mix(U(old_s));
    for(int i=0;i<266;i++)q.q[i]=int(roll(key)%((176<=i&&i<248)?3:9))-((176<=i&&i<248)?1:4);
    local::Network net;net.load(q);
    std::vector<Comparison> compare(2*2*4*108);
    for(int w=0;w<2;w++){
        Map& d=data[w];collect(d,work,w,old_s,old_r);
        const Setup& e=work.env;
        for(int mode=0;mode<2;mode++)for(int rule=0;rule<4;rule++){
            Tissue& fixed=work.probe.ag.tissue;fixed.start(e.salt);Meter m{};
            auto& free=work.live;free.ag.tissue.start(e.salt);
            work.source.init(e.src,e.born,e.perm_s,rule==3?0:rule,rule==3);
            reset(free,work.source.s,Trained);
            for(int t=0;t<108;t++){
                diag42::locate("teacher_parity",t);
                if(t==96)reset(free,e.receptor.s,Trained);
                const int j=t<96?t:t-96;
                auto& row=compare[((w*2+mode)*4+rule)*108+t];
                const auto& b=d.book[mode][rule][j];
                local::Readout act{};double g[16]{};
                int bill=0;row.static_n=fixed.n;
                fixed.update(net,t<96?d.demo[rule][j]:d.rec_eye[j],t<96?b.e:0,t<96?b.f:0,
                      t<96?b.stock:41000,mode?16:1,true,bill,m,&act,g);
                for(int i=0;i<fixed.n;i++){
                    std::memcpy(row.x[i],fixed.z[i].x.v,sizeof(row.x[i]));
                    row.g[i]=float(g[i]);
                }
                for(int k=0;k<4;k++)row.A[k]=float(act.A[k]);
                if(mode&&t<4)duplicate_cells(fixed,t,b.stock,bill,m);
                if(t<96){EXACT("teacher.checkbill",bill,b.bill);EXACT("teacher.checkfrac",fixed.frac,b.frac_out);}
                row.static_x=t<96?b.px:d.drift[j][0];row.static_y=t<96?b.py:d.drift[j][1];
                auto& s=free.scene;auto& a=s.a[0];REQUIRE(a.e>0);
                Vec y[4];pub(s,free.pipe,j,y);
                local::Readout native{};auto& tissue=free.ag.tissue;
                row.native_n=tissue.n;
                Motor motor=tissue.update(net,y,local::clip(a.e/41000.0f-1),local::clip(a.flow/2048.f),
                                     a.e,mode?16:1,false,bill,free.meter,&native);
                for(int k=0;k<4;k++)row.native_A[k]=float(native.A[k]);
                V u=efferent(free.pipe,thrust(motor),a,j);
                if(t<96)u=guide(centre(s,24),a.p,a.v,e.perm_s[rule==3?t/32:e.order[t/32]],t);
                advance_closed(s,u,bill);row.native_x=a.p.x;row.native_y=a.p.y;
            }
        }
    }
    write_file("fixtures.bin",data.data(),data.size()*sizeof(Map));
    write_file("hard_forward.bin",compare.data(),compare.size()*sizeof(Comparison));
    write_file("fixture_q.bin",&q,sizeof(q));
}
inline void produce(){
    std::vector<Map> data(240);
#pragma omp parallel
    {
        REQUIRE(omp_get_num_threads()==16);
        diag42::here.phase="teacher";
        auto heap=std::make_unique<Work>();
#pragma omp for schedule(static)
        for(int w=0;w<240;w++)collect(data[w],*heap,w,285327104,285343488);
    }
    write_file("teacher_data.bin",data.data(),data.size()*sizeof(Map));
}
} // namespace demo42::teacher
