#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include "switches.hpp"

namespace demo42 {
using namespace tide;
namespace old30 {
constexpr L side_length=L(1)<<30;
constexpr int lim=264;
struct Program { int8_t q[266]; };
static_assert(sizeof(Program)==266 && CAP==256 && SPLIT==10 && AXON==1 && TERMINAL==2);
template<class T> inline T clip(T x){return std::clamp(x,T(-1),T(1));}
struct Vec {float v[8];};
struct Response {float v[16];};
// SIMD lanes are OUTPUTS. Neither the index order of a dot product nor the
// order of the contact reductions depends on CPU count or contact degree.
struct Network {
    __m256 hid[22];
    __m512 out[9];
    void load(const Program& dna){
        for(int j=0;j<22;j++){
            float w[8];for(int i=0;i<8;i++)w[i]=float(dna.q[i*22+j])/16.0f;
            hid[j]=_mm256_loadu_ps(w);
        }
        for(int j=0;j<9;j++){
            float w[16]={};for(int i=0;i<10;i++)w[i]=float(dna.q[176+i*9+j])/16.0f;
            out[j]=_mm512_loadu_ps(w);
        }
    }
    inline __m256 self(const Vec& x)const{
        __m256 z=_mm256_setzero_ps();
        #pragma GCC unroll 8
        for(int j=0;j<8;j++)z=_mm256_add_ps(z,_mm256_mul_ps(hid[j],_mm256_set1_ps(x.v[j])));
        return z;
    }
    inline Response eval(__m256 h,const Vec& y,int q,bool exterior,float e,float f)const{
        #pragma GCC unroll 8
        for(int j=0;j<8;j++)h=_mm256_add_ps(h,_mm256_mul_ps(hid[8+j],_mm256_set1_ps(y.v[j])));
        // The unused normal component is exactly zero.
        h=q<2?_mm256_add_ps(h,hid[16+(q&1)]):_mm256_sub_ps(h,hid[16+(q&1)]);
        if(exterior)h=_mm256_add_ps(h,hid[18]);
        h=_mm256_add_ps(h,_mm256_mul_ps(hid[19],_mm256_set1_ps(e)));
        h=_mm256_add_ps(h,_mm256_mul_ps(hid[20],_mm256_set1_ps(f)));
        h=_mm256_max_ps(_mm256_add_ps(h,hid[21]),_mm256_setzero_ps());
        float v[8];_mm256_storeu_ps(v,h);
        __m512 d=_mm512_setzero_ps();
        #pragma GCC unroll 8
        for(int j=0;j<8;j++)d=_mm512_add_ps(d,_mm512_mul_ps(out[j],_mm512_set1_ps(v[j])));
        Response r;_mm512_storeu_ps(r.v,_mm512_add_ps(d,out[8]));return r;
    }
};
struct Box {
    L a[2],b[2];
    L width(int axis)const{return b[axis]-a[axis];}
    L perimeter()const{return 2*(width(0)+width(1));}
    bool operator<(const Box& r)const{
        return a[0]==r.a[0]?a[1]<r.a[1]:a[0]<r.a[0];
    }
};
struct Tile {Box rect;Vec x;};
struct Contact {L len;int side,other;};
struct Readout {double A[4];};
struct Meter {
    L exterior,interior,maint,split,axon,terminal,geom,requests,active_bytes,cells;
};
struct Tissue {
    int n,frac;
    U rng;
    Tile z[CAP];
    // Cached topology. Recomputed after each successful round of cuts.
    int outer,inner,first[CAP+1];
    Contact edges[12*CAP];
    void graph(){
        int next=0;outer=inner=0;
        L span[4]={},area=0;
        for(int i=0;i<n;i++){
            const auto& box=z[i].rect;
            {REQUIRE(i==0||z[i-1].rect<box);}
            {REQUIRE(box.width(0)>0);REQUIRE(box.width(1)>0);}
            area+=box.width(0)*box.width(1);
            first[i]=next;
            for(int q=0;q<4;q++){
                const int a=q&1,b=a^1;
                L wall=q<2?box.b[a]:box.a[a],sum=0;
                if(wall==(q<2?side_length:0)){
                    {REQUIRE(next<12*CAP);}
                    sum=box.width(b);span[q]+=sum;
                    edges[next++]={sum,q,-1};outer++;
                }else for(int j=0;j<n;j++){
                    const auto& other=z[j].rect;
                    if((q<2?other.a[a]:other.b[a])!=wall)continue;
                    L length=std::min(box.b[b],other.b[b])-std::max(box.a[b],other.a[b]);
                    if(length<=0)continue;
                    {REQUIRE(i!=j);REQUIRE(next<12*CAP);}
                    sum+=length;edges[next++]={length,q,j};inner++;
                }
                {REQUIRE(sum==box.width(b));}
            }
        }
        first[n]=next;
        {REQUIRE(!(inner&1));REQUIRE(area==side_length*side_length);REQUIRE(next==outer+inner);}
        for(L a:span){REQUIRE(a==side_length);}
    }
    void start(U salt){
        n=1;frac=0;rng=mix(salt^0x44e30000u);
        z[0]=Tile{Box{{0,0},{side_length,side_length}},Vec{}};
        graph();{REQUIRE(outer==4);REQUIRE(!inner);}
    }
    bool same(const Tissue& t,bool fixed=false)const{
        if(n!=t.n||rng!=t.rng||outer!=t.outer||inner!=t.inner||(!fixed&&frac!=t.frac))return false;
        for(int i=0;i<n;i++){
            if(std::memcmp(&z[i].rect,&t.z[i].rect,sizeof(Box)))return false;
            if(!fixed&&std::memcmp(&z[i].x,&t.z[i].x,sizeof(Vec)))return false;
        }
        return !std::memcmp(first,t.first,(n+1)*sizeof(int))&&!std::memcmp(edges,t.edges,(inner+outer)*sizeof(Contact));
    }
    void copy(const Tissue& t){
        n=t.n;frac=t.frac;rng=t.rng;outer=t.outer;inner=t.inner;
        std::memcpy(z,t.z,n*sizeof(Tile));std::memcpy(first,t.first,(n+1)*sizeof(int));
        std::memcpy(edges,t.edges,(inner+outer)*sizeof(Contact));
    }
    // A cut contributes the two sibling directions, plus a pair for each
    // straddling internal segment and one terminal for each split outer edge.
    // Earlier winners of this round have already changed the partition.
    void divide(int i,int axis,int stock,int& bill,Meter& stats){
        auto& r=z[i].rect;
        int b=axis^1;
        {REQUIRE(r.width(axis)>=2);REQUIRE(!(r.width(axis)&1));}
        L mid=(r.a[axis]+r.b[axis])/2;
        int di=2,do_=int(r.a[b]==0)+int(r.b[b]==side_length);
        for(int j=0;j<n;j++){
            const auto& other=z[j].rect;
            if((r.a[b]==other.b[b]||r.b[b]==other.a[b])&&other.a[axis]<mid&&mid<other.b[axis])di+=2;
        }
        int cost=SPLIT+AXON*pos(di)+TERMINAL*pos(do_);
        if(stock<=bill+cost)return;
        bill+=cost;stats.split+=SPLIT;stats.axon+=AXON*di;stats.terminal+=TERMINAL*do_;
        outer+=do_;inner+=di;
        z[n]=z[i];z[n].rect.a[axis]=mid;r.b[axis]=mid;n++;
    }
    struct Request {int cell,axis;};
    inline Motor update(const Network& net,const Vec* sample,float e,float f,int stock,int cap,
                        bool frozen,int& bill,Meter& stats,Readout* read=nullptr,double* gtrace=nullptr,Vec* plus_trace=nullptr){
        {REQUIRE(n>0);REQUIRE(n<=cap);REQUIRE(cap<=CAP);REQUIRE(stock>0);}
        int cost=frac+n+9*outer+4*inner;
        bill=cost/2048;frac=cost%2048;
        stats.maint+=bill;stats.exterior+=outer;stats.interior+=inner;stats.cells+=n;
        stats.active_bytes+=sizeof(n)+sizeof(frac)+sizeof(rng)+n*sizeof(Tile);
        Vec plus[CAP];Request req[CAP];int nr=0;
        Readout act{};
        for(int i=0;i<n;i++){
            const auto& cell=z[i];const Box& box=cell.rect;
            const auto pref=net.self(cell.x);
            __m512d sum=_mm512_setzero_pd();
            double growth=0,sides[2]={};
            for(int j=first[i];j<first[i+1];j++){
                auto edge=edges[j];int q=edge.side;
                bool wall=edge.other<0;
                const Vec& y=wall?sample[q]:z[edge.other].x;
                auto d=net.eval(pref,y,q,wall,e,f);
                auto dv=_mm512_cvtps_pd(_mm256_loadu_ps(d.v));
                sum=_mm512_add_pd(sum,_mm512_mul_pd(dv,_mm512_set1_pd(double(edge.len))));
                if(wall)act.A[q]+=double(edge.len)*clip(double(d.v[8]));
                double g=double(edge.len)*double(d.v[9]);growth+=g;sides[q&1]+=g;
            }
            auto new_x=_mm512_add_pd(_mm512_cvtps_pd(_mm256_loadu_ps(cell.x.v)),
                        _mm512_div_pd(sum,_mm512_set1_pd(double(box.perimeter()))));
            new_x=_mm512_min_pd(_mm512_set1_pd(1),_mm512_max_pd(_mm512_set1_pd(-1),new_x));
            _mm256_storeu_ps(plus[i].v,_mm512_cvtpd_ps(new_x));
            if(gtrace)gtrace[i]=growth/double(box.perimeter());
            if(plus_trace)plus_trace[i]=plus[i];
            if(!frozen && growth>0){
                L dx=box.width(0),dy=box.width(1);
                if(std::max(dx,dy)<2){stats.geom++;continue;}
                int axis=dx==dy?(sides[0]==sides[1]?int(roll(rng)&1u):int(sides[1]>sides[0])):int(dy>dx);
                req[nr++]={i,axis};
            }
        }
        Motor u{};int raw[4],v[4],s2=0;
        for(int q=0;q<4;q++){
            act.A[q]/=double(side_length);raw[q]=int(16000.0*act.A[q]);
        }
        if(read)*read=act;
        for(int q=0;q<4;q++){
            v[q]=bound(raw[q]-raw[(q+2)&3],16000);
            s2+=sq(pos(v[q]));
        }
        int scale0=hi(lim,root(s2+96*96));
        for(int q=0;q<4;q++)u.lane[q]=pos(v[q])*lim/scale0;
        for(int i=0;i<n;i++)z[i].x=plus[i];
        stats.requests+=nr;
        if(nr>1)for(int j=0;j<nr;j++){int i=roll(rng)%(j+1);std::swap(req[j],req[i]);}
        int old=n;
        for(int j=0;j<nr&&n<cap;j++)divide(req[j].cell,req[j].axis,stock,bill,stats);
        if(n>old){
            int out=outer,in=inner;
            std::sort(z,z+n,[](const Tile& a,const Tile& b){return a.rect<b.rect;});
            graph();{REQUIRE(outer==out);REQUIRE(inner==in);}
        }
        {REQUIRE(bill>=0);}
        return u;
    }
    inline Motor decide(const Network& net,const Sense& delayed,int stock,int flow,int cap,
                        bool frozen,int& bill,Meter& stats){
        Vec sample[4];
        for(int q=0;q<4;q++)for(int j=0;j<8;j++)
            sample[q].v[j]=channel(delayed,(j+2*(j>=6))*64+16*q,nullptr)/4096.0f;
        return update(net,sample,clip(stock/41000.0f-1.0f),clip(flow/2048.0f),stock,cap,frozen,bill,stats);
    }
};
} // namespace local
} // namespace demo42
