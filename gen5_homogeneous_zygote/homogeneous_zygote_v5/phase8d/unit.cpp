#include "tariff.hpp"
#include <algorithm>
#include <cmath>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <fstream>
using namespace tide;
using namespace anonymous_bus;
void isolate(){
    // Hold topology, energy, RNG and motor-facing information constant. Exercise
    // disconnected cells, and a real cable with both signals clamped.
    for(int kind=0;kind<2;kind++){
        Pool a{};DNA g{};g.x[54]=-128;g.x[68]=-128;g.x[72]=-128;
        germ(a,1100867030);int bill=0;
        divide_cell(a,a.z[0],0,bill,BIRTH,g.x);
        assert(a.muscular==1&&a.z[0].degree==1&&a.z[1].no==0);
        if(!kind){a.z[0].degree=a.z[1].degree=0;a.bonded=0;}
        Pool b=a;int different=0;
        Wiring one{},two{};for(int i=0;i<D*K;i++)one.in[i]=two.in[i]=i;
        for(int i=0;i<4;i++)one.out[i]=two.out[i]=i;
        for(int j=0;j<T;j++){
            int c=0,d=0;
            for(int k=0;k<4;k++){
                int ix=receptor(a.z[0],k);
                one.ports[ix]=two.ports[ix]=32+((j+k)%11)*20;
                two.ports[receptor(a.z[1],k)]=195+36*((j+k)%13);
            }
            Sense f{};
            Motor u=tick(a,g,f,j%7?-51:-601,BIRTH,2,Isolate,c,&one);
            Motor v=tick(b,g,f,j%7?-51:-601,BIRTH,2,Isolate,d,&two);
            assert(a.n==2&&b.n==2&&a.muscular==1&&b.muscular==1);
            assert(!memcmp(&a.z[0],&b.z[0],sizeof(Cell))&&!memcmp(&u,&v,sizeof u));
            different+=a.z[1].ca_max!=b.z[1].ca_max;
        }
        assert(different>0);
    }
    Pool a{};a.n=4;a.z[0].ca_max=820;
    for(int k=1;k<4;k++){a.z[k].degree=1;a.z[k].in[0].src=k-1;}
    exchange(a,Intact);
    assert(a.z[0].last_ca==820&&a.z[1].last_ca==820&&a.z[2].last_ca==820&&!a.z[3].last_ca);
    exchange(a,Intact);for(int k=0;k<4;k++)assert(!a.z[k].last_ca);
}
static void relabel(Marks& m,const Marks& rename,int n){
    for(int j=0;j<n;j++){
        m.pol[j]*=rename.pol[m.index[j]];
        m.index[j]=rename.index[m.index[j]];
    }
}
int main(int argc,char**argv){
    assert(argc==4&&sizeof(DNA)==80&&sizeof(Cell)==264&&sizeof(Edge)==12);
    DNA g[3]{};
    for(int i=0;i<3;++i){
        std::ifstream f(argv[i+1],std::ios::binary);
        f.read((char*)&g[i],80);assert(f.good()&&f.peek()==EOF);
    }
    isolate();
    int decisions=0,changed=0,active=0,nmax=0;
    U key=0x23ef4d5au;
    constexpr int variants[]={Intact,Fixed,Isolate,Synchronize,StopRate,Intact};
    for(int b=0;b<24;b++){
        auto& dna=g[b%3];int ns=2+b,na=1+b%7;
        Socket a{};a.birth(ns,na,roll(key),b<7?1:CAP,variants[b%6]);auto z=a;
        assert(a.p.n==1&&!a.p.bonded&&!a.p.divisions&&a.p.muscular==1);
        assert(!a.p.z[0].aff.w&&!a.p.z[0].out.w);
        Marks rs{},ra{};rs.fill(ns,key);ra.fill(na,key);
        relabel(z.sense_map,rs,ns);for(auto& f:z.fan)relabel(f,ra,na);
        int axis[PINS]={};
        int reach[PINS]={};
        for(int i=0;i<BUNDLES;i++)reach[a.sense_map.index[i%ns]]++;
        assert(*std::min_element(reach,reach+ns)>0);
        for(int j=0;j<512;j++){
            int x[PINS]{},y[PINS]{},u[PINS]{},v[PINS]{};
            for(int k=0;k<ns;k++){
                x[k]=int(roll(key)%2049)-1024;
                y[rs.index[k]]=rs.pol[k]*x[k];
            }
            Pool reference=a.p;int bill=0;
            int fee=a.act(dna,x,u);assert(fee==z.act(dna,y,v));
            auto check=tick(reference,dna,Sense{},a.flux,a.stock,a.cap,a.cut,bill,&a.w);
            assert(!memcmp(&reference,&a.p,sizeof reference)&&bill==fee&&!memcmp(&check,&a.p.copy,sizeof check));
            assert(!memcmp(&a.p,&z.p,sizeof a.p));
            for(int k=0;k<na;k++){
                assert(u[k]==ra.pol[k]*v[ra.index[k]]&&ab(u[k])<=1024);
                axis[k]+=u[k]!=0;
            }
            nmax=hi(nmax,a.p.n);
            int net=int(roll(key)%601)-260;
            a.feedback(net);z.feedback(net);++decisions;
        }
        for(int k=0;k<na;k++){assert(axis[k]>0);active+=b<7;}
    }
    // 4-in 1-out oscillator, one lifetime with no midlife resets.
    Socket o{};o.birth(4,1,892753,CAP,Intact);double x=0,y=0;int count=0;
    for(int t=0;t<2112;t++){
        int seen[]={bound(int(x*1024),1024),bound(int(y*1024),1024),int(36*std::sin(t*.13)),0},u[1];
        meter::Before pre(o.p);o.act(g[0],seen,u);count+=u[0]!=0;
        y=.72*y-.09*x+.022*u[0]/1024.;x+=y;
        o.feedback(int(62*std::max(0.,1.-std::abs(x)))-8-u[0]*u[0]/65536-pre.tax(o.p,!t));
        assert(std::isfinite(x));
    }
    assert(count>0);
    // Algebraic push-pull response, independent of whether cortex learned a mapping.
    for(int a=1;a<=7;a++){
        Socket z{};z.birth(4,a,roll(key),1,Intact);
        for(int sign:{-1,1}){
            Terminals t{};t.count=1;t.volts[0][0]=10000*sign;t.volts[0][2]=-10000*sign;
            int u[PINS]{},v[PINS]{};z.decode(g[0],t,Motor{},u);
            t.volts[0][0]*=-1;t.volts[0][2]*=-1;z.decode(g[0],t,Motor{},v);
            for(int j=0;j<a;j++){assert(u[j]==-v[j]);changed+=(v[j]!=0);}
        }
    }
    assert(changed>=50);
    printf("{\"signed_maps\":24,\"pool_comparisons\":%d,\"single_active_axes\":%d,\"isolate_ticks\":1536,\"isolate_diff\":0,\"max_test_n\":%d,\"pasture_ticks\":2112,\"pasture_nonzero\":%d,\"push_pull_nonzero\":%d,\"native_tick_diff\":0}\n",decisions,active,nmax,count,changed);
}
