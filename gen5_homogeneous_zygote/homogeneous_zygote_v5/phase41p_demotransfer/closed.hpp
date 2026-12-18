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
namespace demo41 {
using namespace tide;
static_assert(CAP==256 && sizeof(DNA)==80 && sizeof(Edge)==130 && FAN==16);
enum {Bio, PubBand, CopyDemo, NoMem, Drift0, GeomCopy};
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
inline V guide(V center,V p,V v,int d,int t){
    V target=center;
    if(t%32<14)target=target+scale(cardinal(d),1200,256);
    return limit(scale(target-p,4,1)-scale(v,16,1),1024);
}
inline void closed_ledger(Lagoon& s){
    // The sealed ledger checks both total water and each mass identity. All
    // stores start empty and there is no coast call that could change a store.
    ledger13(s,false);
    assert(!s.boundaryV);
    int total=0;
    for(int k=0;k<6;k++){
        assert(!s.stock0[k]&&!s.ventOut[k]&&!s.drainOut[k]&&!s.boundaryM[k]);
        assert(s.b[24].m[k]==0 && s.b[24].c[k]==0);
        total+=s.extracted[k];
    }
    const Animal& a=s.a[0];
    assert(a.absorbed==total);
    L z=L(a.income)-a.loss-BASE*a.aliveTicks-a.hurt-a.motor-a.rent;
    assert(a.e==std::max<L>(0,BIRTH+z));
}
struct Closed4Arm {
    Lagoon s;
    void init(int seed,const Animal& born,const int *perm,int target,bool empty){
        std::memset(&s,0,sizeof(s));
        s.env=1;s.n=1;s.photons=mix(U(seed)^0x720bf80cu);
        U r=mix(U(seed)^29877203u);
        coast_map(s,r,4,false);
        s.b[24].rx=s.b[24].ry=s.b[23].rx=s.b[17].ry=300;
        assert(s.nodes==49 && s.species==6 && s.pitch==1781);
        for(int d=0;d<4;d++)assert(pore(s,24,d)==300);
        for(int j=0;j<49;j++){
            auto& b=s.b[j];
            assert(15376<=b.water&&b.water<=17392&&b.water+b.bed==16384);
            if(j%7!=6)assert(120<=b.rx&&b.rx<=790);
            if(j/7!=6)assert(120<=b.ry&&b.ry<=790);
        }
        for(int k=0;k<6;k++){
            s.eps[k]=k/2==target?1:-1;
            if(!empty)for(int step=1;step<=2;step++){
                Basin& b=s.b[24+step*delta(perm[k/2])];
                b.m[k]=22500;b.c[k]=density(b.m[k],b.water);
                assert(1324<=b.c[k]&&b.c[k]<=1498&&b.c[k]*300/512/1024==0);
            }
        }
        s.a[0]=born;
        ledger13(s,true);
        for(int k=0;k<6;k++)assert(s.pool0[k]==(empty?0:45000));
        closed_ledger(s);
    }
};
struct Setup {
    int world,src,rec,salt,perm_s[4],perm_r[4],order[3],target;
    Animal born;
    Closed4Arm receptor;
    void init(int w,int ss,int rs,int cap,Lagoon& native){
        world=w;src=ss+w;rec=rs+w;salt=src^0x54dbdc4;target=w%3;
        fy(perm_s,mix(U(src)^0x243f6a88u));
        fy(perm_r,mix(U(rec)^0x243f6a88u));
        fy(order,mix(U(src)^0x85a308d3u));
        flood(native,{src,4,salt,cap,1},1);
        Animal& a=native.a[0];
        a.p=centre(native,24);a.v={};a.force={};a.flow=0;
        born=a;
        assert(born.e==BIRTH && born.eye==born.limb);
        receptor.init(rec,born,perm_r,target,false);
    }
};
inline void advance_closed(Lagoon& s,V u,int bill){
    assert(s.n==1 && s.a[0].e>0);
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
struct PublicState {int value[3];V axis;};
struct DemoCache {V axis[3];int maxflow,produced,segment;};
inline void remember(PublicState& m,DemoCache& q,int t,int flow){
    if(flow>q.maxflow){
        assert(t>=1 && t<96);
        q.produced=t-1;q.segment=q.produced/32;q.maxflow=flow;
        m.axis=q.axis[q.segment];
    }
}
inline V components(int x,int y,const int* fibers){
    int v[4]={pos(x),pos(y),pos(-x),pos(-y)};
    const int s2=sq(x)+sq(y),sc=hi(1,root(s2));
    Motor m{};
    if(s2)for(int q=0;q<4;q++)m.lane[q]=I(v[q]*416/sc);
    else{
        assert(fibers);
        m.lane[std::max_element(fibers,fibers+4)-fibers]=416;
    }
    V out=limit(thrust(m),416);
    assert(norm(out)<=416);
    return out;
}
inline V replay(V axis){return components(axis.x,axis.y,nullptr);}
inline V policy(int kind,PublicState& m,const Sense& raw,int flow,bool freeze,int* y){
    int tot[3]={};
    for(int b=0;b<3;b++)for(int q=0;q<4;q++){
        y[4*b+q]=channel(raw,b*64+q*16,nullptr);
        tot[b]+=y[4*b+q];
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
struct Agent {Pool p;PublicState mem;};
struct State {Agent ag; Lagoon scene; Transit pipe;};
inline void clear_synthesis(Pool& p){for(int i=0;i<p.n;i++)p.z[i].synthesis=0;}
inline int cells(const State& state,int kind){return kind==Bio?state.ag.p.n:0;}
inline void copy_agent(Agent& dst,const Agent& src,int kind){
    if(kind==Bio)duplicate(dst.p,src.p);else dst.mem=src.mem;
}
inline void reset(State& state,const Lagoon& base,int kind){
    duplicate(state.scene,base);state.pipe={};
    if(kind==Bio)clear_synthesis(state.ag.p);
    const Animal& a=state.scene.a[0];
    assert(!state.scene.clock&&eq(a.p,centre(base,24))&&!norm2(a.v)&&!norm2(a.force)&&!a.flow&&a.e==41000);
    assert(!a.hurt&&!a.rent&&!a.aliveTicks&&!a.motor&&!a.income&&!a.loss&&!a.absorbed);
}
inline void frozen_check(const Pool& in,const Pool& out){
    assert(in.n==out.n&&in.divisions==out.divisions&&in.deaths==out.deaths&&in.bonded==out.bonded&&in.pruned==out.pruned);
    assert(in.muscular==out.muscular&&in.sensory==out.sensory&&in.created==out.created&&in.lost==out.lost&&in.recycled==out.recycled);
    for(int i=0;i<in.n;i++){
        const Cell& a=in.z[i];const Cell& b=out.z[i];
        assert(a.na==b.na&&a.no==b.no&&a.degree==b.degree&&0<=a.degree&&a.degree<=FAN);
        assert(eq(a.quad,b.quad)&&b.synthesis==0);
        assert(eq(a.aff,b.aff)&&eq(a.out,b.out)&&eq(a.in,b.in));
    }
}
} // namespace demo41

