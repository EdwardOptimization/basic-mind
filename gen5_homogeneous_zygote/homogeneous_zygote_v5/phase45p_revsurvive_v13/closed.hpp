#pragma once
#ifdef NDEBUG
#error "Assertions required"
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include "switches.hpp"
#include "schema.hpp"
#include "localop.hpp"
namespace demo42 {
using namespace tide;
static_assert(CAP==256 && sizeof(DNA)==80 && sizeof(Edge)==130 && FAN==16);
enum {Bio, PubBand, CopyDemo, NoMem, Drift0, GeomCopy, RevBand, FleeNoMem, Trained, Untrained=Trained, Delta, OneCell, Grow, Aux, AuxSingle};
constexpr Flags Frozen{false,true,true,true};
template<class T> bool eq(const T& a,const T& b){return std::memcmp(&a,&b,sizeof(a))==0;}
template<class T> void duplicate(T& a,const T& b){std::memcpy(&a,&b,sizeof(a));}
template<int N> void fy(int (&v)[N],U r){
    for(int k=0;k<N;k++){int q=roll(r)%(k+1);v[k]=k;std::swap(v[k],v[q]);}
}
inline int inverse(int chart){return (chart&65536)?chart:((-chart)&65535);}
inline int band(int j,const int *perm){
    for(int b=0;b<3;b++)if(j==24+delta(perm[b]))return b;
    return -1;
}
inline int band_ext(int box,const int* perm){
    for(int b=0;b<3;b++){
        int d=delta(perm[b]);
        if(box==24+d||box==24+2*d)return b;
    }
    return -1;
}
inline V guide(V center,V p,V v,int d,int t){
    V target=center;
    if(t%32<14)target=target+scale(cardinal(d),1200,256);
    return limit(scale(target-p,4,1)-scale(v,16,1),1024);
}
inline void closed_ledger(Lagoon& s){
    // Measure the quantities explicitly before entering the immutable ledger.
    L water=0,pool[S]={},total=0;
    for(int j=0;j<s.nodes;j++){
        const auto& b=s.b[j];diag42::here.basin=j;
        HARD_COMPARE("closed.water_positive",b.water,>,0);
        EXACT("closed.reserve",b.store,0);
        EXACT("closed.flat",b.water+b.bed,16384);
        EXACT("closed.flux.x",b.flux.x,0);EXACT("closed.flux.y",b.flux.y,0);
        water+=b.water;
        for(int k=0;k<S;k++){
            if(b.m[k]<0){diag42::here.species=k;HARD_COMPARE("closed.mass_floor",b.m[k],>=,0);}
            pool[k]+=b.m[k];
        }
    }
    diag42::here.basin=-1;
    EXACT("closed.water",water,s.water0);
    EXACT("closed.boundaryV",s.boundaryV,0);
    for(int k=0;k<S;k++){
        diag42::here.species=k;
        EXACT("closed.stock0",s.stock0[k],0);
        EXACT("closed.vent",s.ventOut[k],0);
        EXACT("closed.drain",s.drainOut[k],0);
        EXACT("closed.boundaryM",s.boundaryM[k],0);
        EXACT("closed.center_mass",s.b[24].m[k],0);
        EXACT("closed.center_density",s.b[24].c[k],0);
        HARD_COMPARE("closed.extracted",s.extracted[k],>=,0);
        EXACT("closed.solute",pool[k]+s.extracted[k],s.pool0[k]);
        total+=s.extracted[k];
    }
    diag42::here.species=-1;
    const Animal& a=s.a[0];
    EXACT("closed.absorbed",a.absorbed,total);
    L z=L(a.income)-a.loss-BASE*a.aliveTicks-a.hurt-a.motor-a.rent;
    EXACT("closed.energy",a.e,std::max<L>(0,BIRTH+z));
    ledger13(s,false);
}
struct Closed4Arm {
    Lagoon s;
    void init(int seed,const Animal& born,const int *perm,int target,bool empty,int umax=1850){
        std::memset(&s,0,sizeof(s));
        s.env=1;s.n=1;s.photons=mix(U(seed)^0x720bf80cu);
        U r=mix(U(seed)^29877203u);
        coast_map(s,r,4,false);
        EXACT("production.standard_umax",s.umax,1850);
        EXACT("production.Km",s.km,3100);
        EXACT("production.quantum",s.quantum,4);
        REQUIRE(umax==1850||umax==1000);s.umax=umax;
        s.b[24].rx=s.b[24].ry=s.b[23].rx=s.b[17].ry=300;
        {REQUIRE(s.nodes==49);REQUIRE(s.species==6);REQUIRE(s.pitch==1781);}
        for(int d=0;d<4;d++)REQUIRE(pore(s,24,d)==300);
        for(int j=0;j<49;j++){
            auto& b=s.b[j];
            {REQUIRE(15376<=b.water);REQUIRE(b.water<=17392);REQUIRE(b.water+b.bed==16384);}
            if(j%7!=6){REQUIRE(120<=b.rx);REQUIRE(b.rx<=790);}
            if(j/7!=6){REQUIRE(120<=b.ry);REQUIRE(b.ry<=790);}
        }
        for(int k=0;k<6;k++){
            s.eps[k]=k/2==target?1:-1;
            if(!empty)for(int step=1;step<=2;step++){
                Basin& b=s.b[24+step*delta(perm[k/2])];
                b.m[k]=22500;b.c[k]=density(b.m[k],b.water);
                {REQUIRE(1324<=b.c[k]);REQUIRE(b.c[k]<=1498);REQUIRE(b.c[k]*300/512/1024==0);}
            }
        }
        s.a[0]=born;
        ledger13(s,true);
        for(int k=0;k<6;k++)REQUIRE(s.pool0[k]==(empty?0:45000));
        closed_ledger(s);
    }
};
struct Setup {
    int world,src,rec,salt,perm_s[4],perm_r[4],order[3],target;
    Animal born;
    Closed4Arm receptor;
    void init(int w,int ss,int rs,int cap,Lagoon& native){
        diag42::here.world=w;
        world=w;src=ss+w;rec=rs+w;salt=src^0x54dbdc4;target=(w/4)%3;
        fy(perm_s,mix(U(src)^0x243f6a88u));
        int rel=w%4;
        int d=perm_s[rel==3?3:(target+rel)%3];perm_r[target]=d;
        int slots[3],k=0;fy(slots,mix(U(rec)^0x243f6a88u));
        for(int j=0;j<4;j++)if(j!=target){
            int v=slots[k++];perm_r[j]=v+(v>=d);
        }
        fy(order,mix(U(src)^0x85a308d3u));
        flood(native,{src,4,salt,cap,1},1);
        Animal& a=native.a[0];
        a.p=centre(native,24);a.v={};a.force={};a.flow=0;
        born=a;
        {REQUIRE(born.e==BIRTH);REQUIRE(born.eye==born.limb);}
        receptor.init(rec,born,perm_r,target,false,1000);
    }
};
inline void advance_closed(Lagoon& s,V u,int bill){
    {REQUIRE(s.n==1);REQUIRE(s.a[0].e>0);}
    tide_step(s,false);
    Animal& a=s.a[0];int before=a.e;
    a.aliveTicks++;int j=boxof(s,a.p);
    V w=velocity(s.b[j]),drift=w+scale(a.v-w,256-a.drag,256);
    V v=limit(drift+scale(u,1,a.mass),114);
    int mx=pos(norm2(v-w)-norm2(drift-w))*a.mass/15500+norm2(v-drift)/110;
    a.rent+=bill;a.motor+=mx;spend(a,BASE+mx+bill);
    if(a.e){
        a.force={};a.v=v;a.p=a.p+v;confine(s,a,j);
    }
    a.contacts=0;
    uptake(s);
    a.flow=a.e-before;
    closed_ledger(s);
}
struct Transient {int ema[3][4];V entry;int flee;};
struct PublicState {int value[3];V axis;Transient transient;};
struct DemoCache {V axis[3];int maxflow,produced,segment;};
inline void remember(PublicState& m,DemoCache& q,int t,int flow){
    if(flow>q.maxflow){
        {REQUIRE(t>=1);REQUIRE(t<96);}
        q.produced=t-1;q.segment=q.produced/32;q.maxflow=flow;
        m.axis=q.axis[q.segment];
    }
}
inline V components(L x,L y,const int* fibers){
    if(!x&&!y&&!fibers)return V{};
    const L v[4]={std::max<L>(0,x),std::max<L>(0,y),std::max<L>(0,-x),std::max<L>(0,-y)};
    const L s2=x*x+y*y;
    // Same integer square root as base.hpp with 64-bit corrections.
    L sc=L(__builtin_sqrtf(float(s2)));
    sc=sc-(sc*sc>s2)+((sc+1)*(sc+1)<=s2);
    REQUIRE(sc*sc<=s2 && s2<(sc+1)*(sc+1));
    Motor m{};
    if(s2)for(int q=0;q<4;q++)m.lane[q]=I(v[q]*264/sc);
    else m.lane[std::max_element(fibers,fibers+4)-fibers]=264;
    V out=limit(thrust(m),264);
    REQUIRE(norm(out)<=264);
    return out;
}
inline V revision(int kind,PublicState& mem,const int* y,const int* x8,const int* x9,int flow,bool freeze){
    int tot[3]{},etot[3]{};
    auto& h=mem.transient;
    auto& em=h.ema;
    auto& val=mem.value;
    V& en=h.entry;
    for(int b=0;b<3;b++)for(int q=0;q<4;q++){
        int inp=y[b*4+q];em[b][q]=int((3LL*em[b][q]+inp)/4);
        tot[b]+=inp;etot[b]+=em[b][q];
    }
    const int dom=std::max_element(tot,tot+3)-tot;
    const bool rev=kind==RevBand;
    if(!freeze && tot[dom]>=200){
        if(flow < -120){
            if(rev){
                val[dom]=-2;
                if(val[0]==-2 && val[1]==-2 && val[2]==-2)
                    for(int j=0;j<3;j++)if(j!=dom)val[j]=0;
            }else h.flee=24;
        }else if(rev && flow>0)val[dom]=2;
    }
    const int cx=(x9[0]-x9[2])/4,cy=(x9[1]-x9[3])/4;
    if(tot[dom]>=256 && (rev?val[dom]<0:h.flee>0)){
        if(!rev)--h.flee;
        if(!en.x&&!en.y)return components(y[dom*4+2]-y[dom*4],y[dom*4+3]-y[dom*4+1],nullptr);
        if(ab(en.x)>=ab(en.y))return components(en.x>0?-264:264,cy,nullptr);
        return components(cx,en.y>0?-264:264,nullptr);
    }
    if(!rev&&tot[dom]<256)h.flee=0;
    int tb=-1;
    int best=*std::max_element(val,val+3);
    for(int b=0;b<3;b++)if((!rev || (val[b]==best && val[b]>=0)) && (tb<0 || etot[b]>etot[tb]))tb=b;
    const int tx=tb<0?0:em[tb][0]-em[tb][2],ty=tb<0?0:em[tb][1]-em[tb][3];
    if(ab(tx)+ab(ty)>=24){
        if(tot[dom]<200)en=ab(tx)>=ab(ty)?V{tx>0?264:-264,0}:V{0,ty>0?264:-264};
        return components(4LL*tx+2LL*(x8[0]-x8[2])+cx,4LL*ty+2LL*(x8[1]-x8[3])+cy,nullptr);
    }
    L gx=cx,gy=cy;
    if(rev){
        for(int b=0;b<3;b++)if(val[b]<0){
            gx-=3LL*(em[b][0]-em[b][2]);gy-=3LL*(em[b][1]-em[b][3]);
        }
        if(std::abs(gx)+std::abs(gy)<16 && (en.x||en.y)){gx=-en.x;gy=-en.y;}
    }
    return components(gx,gy,tb<0?nullptr:em[tb]);
}
inline V replay(V axis){return components(axis.x,axis.y,nullptr);}
inline V policy(int kind,PublicState& m,const Sense& raw,int flow,bool freeze,int* y){
    int tot[3]={};
    for(int b=0;b<3;b++)for(int q=0;q<4;q++){
        y[4*b+q]=channel(raw,b*64+q*16,nullptr);
        tot[b]+=y[4*b+q];
    }
    if(kind==RevBand||kind==FleeNoMem){
        for(int q=0;q<4;q++){
            y[12+q]=channel(raw,512+16*q,nullptr);
            y[16+q]=channel(raw,576+16*q,nullptr);
        }
        return revision(kind,m,y,y+12,y+16,flow,freeze);
    }
    if(kind==Drift0)return {};
    if((kind==CopyDemo || kind==GeomCopy) && norm2(m.axis)>0)return replay(m.axis);
    if(kind==PubBand&&!freeze&&(flow>0||flow < -200)){
        int dom=std::max_element(tot,tot+3)-tot;
        if(tot[dom]>=40)m.value[dom]+=(flow>0?1:-1);
    }
    int b=0;
    for(int j=1;j<3;j++)
        if(m.value[j]>m.value[b]||(m.value[j]==m.value[b]&&tot[j]>tot[b]))b=j;
    return components(y[4*b]-y[4*b+2],y[4*b+1]-y[4*b+3],y+4*b);
}
inline int controller(int code){
    constexpr int refs[]={RevBand,PubBand,FleeNoMem,NoMem,Drift0,CopyDemo};
    REQUIRE(code>=0 && code<=94);
    if(code<6)return refs[code];
    if(code==6)return OneCell;
    if(code<10)return Grow;
    if(code<22)return Delta;
    if(code<34)return Untrained;
    if(code<70)return Bio;
    if(code<76)return AuxSingle;
    return code<94?Aux:GeomCopy;
}
inline int capacity(int code){
    if(code<6||code==94)return 0;
    if(code==6)return 16;
    if(code<10)return 16<<(2*(code-7));
    if(code<34)return ((code-10)%12)<6?16:256;
    if(code<70)return 16<<(2*((code-34)/12));
    if(code<76)return 1;
    return 16<<(2*((code-76)/6));
}
inline int cluster_index(int code){
    if(!capacity(code))return -1;
    if(code<10)return 0;
    if(code<34)return (code-10)%6;
    if(code<70)return (code-34)%12;
    return (code-70)%6;
}
struct Agent {Pool p;PublicState mem;local::Tissue tissue;};
struct State {Agent ag; Lagoon scene; Transit pipe;local::Meter meter;int frac0;};
inline void clear_synthesis(Pool& p){for(int i=0;i<p.n;i++)p.z[i].synthesis=0;}
inline int cells(const State& state,int kind){return kind==Bio?state.ag.p.n:kind>=Trained?state.ag.tissue.n:0;}
inline void copy_agent(Agent& dst,const Agent& src,int kind){
    if(kind==Bio)duplicate(dst.p,src.p);else if(kind>=Trained)dst.tissue.copy(src.tissue);else dst.mem=src.mem;
}
inline void reset(State& state,const Lagoon& base,int kind){
    duplicate(state.scene,base);state.pipe={};state.meter={};
    state.frac0=kind>=Trained?state.ag.tissue.frac:kind==Bio?state.ag.p.frac:0;
    if(kind==Bio)clear_synthesis(state.ag.p);
    if(kind==RevBand||kind==FleeNoMem){
        state.ag.mem.transient={};
        REQUIRE(eq(state.ag.mem.transient,Transient{}));
        if(kind==FleeNoMem)for(int x:state.ag.mem.value)EXACT("flee.no_val",x,0);
    }
    const Animal& a=state.scene.a[0];
    {REQUIRE(!state.scene.clock);REQUIRE(eq(a.p,centre(base,24)));REQUIRE(!norm2(a.v));REQUIRE(!norm2(a.force));REQUIRE(!a.flow);REQUIRE(a.e==41000);}
    {REQUIRE(!a.hurt);REQUIRE(!a.rent);REQUIRE(!a.aliveTicks);REQUIRE(!a.motor);REQUIRE(!a.income);REQUIRE(!a.loss);REQUIRE(!a.absorbed);}
}
inline void frozen_check(const Pool& in,const Pool& out){
    {REQUIRE(in.n==out.n);REQUIRE(in.divisions==out.divisions);REQUIRE(in.deaths==out.deaths);REQUIRE(in.bonded==out.bonded);REQUIRE(in.pruned==out.pruned);}
    {REQUIRE(in.muscular==out.muscular);REQUIRE(in.sensory==out.sensory);REQUIRE(in.created==out.created);REQUIRE(in.lost==out.lost);REQUIRE(in.recycled==out.recycled);}
    for(int i=0;i<in.n;i++){
        const Cell& a=in.z[i];const Cell& b=out.z[i];
        {REQUIRE(a.na==b.na);REQUIRE(a.no==b.no);REQUIRE(a.degree==b.degree);REQUIRE(0<=a.degree);REQUIRE(a.degree<=FAN);}
        {REQUIRE(eq(a.quad,b.quad));REQUIRE(b.synthesis==0);}
        {REQUIRE(eq(a.aff,b.aff));REQUIRE(eq(a.out,b.out));REQUIRE(eq(a.in,b.in));}
    }
}
} // namespace demo42
