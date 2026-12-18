#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include "switches.hpp"
#include "diagnostics.hpp"

namespace demo42 {
using namespace tide;
namespace local {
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
// Quantities are sums of dyadic units, in units of 2^-255.  The unit
// square is bit 255.  A valid tree with <=255 cuts needs no other bit.
struct Dyadic {
    uint64_t limb[4]{};
    void add(int d){
        HARD_COMPARE("dyadic.exponent_min",d,>=,0);
        HARD_COMPARE("dyadic.exponent_max",d,<=,255);
        const int k=255-d;
        int j=k/64;uint64_t a=uint64_t(1)<<(k%64);
        for(;;){
            HARD_COMPARE("dyadic.carry_out",j,<,4);
            const uint64_t w=limb[j];limb[j]+=a;
            if(limb[j]>=w)break;
            j++;a=1;
        }
    }
    std::string hex()const{
        std::ostringstream out;out<<"0x"<<std::hex<<std::setfill('0');
        for(int i=3;i>=0;i--)out<<std::setw(16)<<limb[i];
        return out.str();
    }
    void check(const char* label,int depth,const char* file,int line)const{
        Dyadic want;want.add(depth);
        if(std::memcmp(limb,want.limb,sizeof(limb)))diag42::fail(label,hex(),want.hex(),file,line);
    }
};
#define VERIFY_DYADIC(x,label,d) (x).check(label,d,__FILE__,__LINE__)
using U128=diag42::U128;
constexpr U128 LAST=~U128(0);
inline const auto length_at=[]{
    std::array<double,129> a{};
    for(int d=0;d<=128;d++)a[d]=std::ldexp(1.0,-d);
    return a;
}();
struct Box {
    U128 lo[2],hi[2];
    uint8_t depth[2];
    static Box root_box(){return Box{{0,0},{LAST,LAST},{0,0}};}
    bool wall(int q)const{return q<2?hi[q]==LAST:lo[q&1]==0;}
    bool touches(const Box& other,int side)const{
        int a=side&1;
        if(side<2)return hi[a]!=LAST&&other.lo[a]==hi[a]+1;
        return lo[a]!=0&&other.hi[a]==lo[a]-1;
    }
    bool adjacent(const Box& other,int a)const{return touches(other,a)||touches(other,a+2);}
    double width(int a)const{return length_at[depth[a]];}
    double perimeter()const{return 2*(width(0)+width(1));}
    bool operator<(const Box& o)const{
        return lo[0]==o.lo[0]?lo[1]<o.lo[1]:lo[0]<o.lo[0];
    }
    bool same(const Box& o)const{
        for(int a=0;a<2;a++)
            if(lo[a]!=o.lo[a]||hi[a]!=o.hi[a]||depth[a]!=o.depth[a])return false;
        return true;
    }
    void validate(int n)const{
        for(int a=0;a<2;a++){
            diag42::here.side=a;
            int d=depth[a];
            HARD_COMPARE("geometry.axis_depth",d,<=,128);
            HARD_COMPARE("geometry.nonempty",lo[a],<=,hi[a]);
            U128 mask=d==128?0:(LAST>>d);
            EXACT("geometry.length",hi[a]-lo[a],mask);
            EXACT("geometry.alignment",lo[a]&mask,U128(0));
        }
        HARD_COMPARE("geometry.longest_side_rule",std::abs(int(depth[0])-int(depth[1])),<=,1);
        HARD_COMPARE("geometry.path_cuts",depth[0]+depth[1],<,n);
    }
};
struct Tile {Box rect;Vec x;};
struct Contact {double len;int side,other;};
struct Readout {double A[4];};
struct Meter {
    L exterior,interior,maint,split,axon,terminal,geom,requests,active_bytes,cells;
};
struct Tissue {
    int n,frac;
    U rng;
    Tile z[CAP];
    // Cached topology, not part of the controller's persistent information.
    int outer,inner,first[CAP+1];
    Contact edges[12*CAP];
    void graph(){
        int next=0;outer=inner=0;
        Dyadic area{},span[4]{};
        for(int i=0;i<n;i++){
            diag42::here.cell=i;
            const auto& box=z[i].rect;box.validate(n);
            if(i)REQUIRE(z[i-1].rect<box);
            area.add(box.depth[0]+box.depth[1]);
            first[i]=next;
            for(int q=0;q<4;q++){
                diag42::here.side=q;
                const int b=(q&1)^1;
                Dyadic sum{};
                if(box.wall(q)){
                    HARD_COMPARE("wall.contact_buffer",next,<,12*CAP);
                    int d=box.depth[b];sum.add(d);span[q].add(d);
                    edges[next++]={length_at[d],q,-1};outer++;
                }else for(int j=0;j<n;j++){
                    const auto& other=z[j].rect;
                    if(!box.touches(other,q))continue;
                    U128 begin=std::max(box.lo[b],other.lo[b]);
                    U128 end=std::min(box.hi[b],other.hi[b]);
                    if(begin>end)continue;
                    HARD_COMPARE("inner.self",i,!=,j);
                    HARD_COMPARE("inner.contact_buffer",next,<,12*CAP);
                    int depth=std::max(box.depth[b],other.depth[b]);
                    EXACT("inner.aligned_intersection",end-begin,depth==128?U128(0):(LAST>>depth));
                    sum.add(depth);edges[next++]={length_at[depth],q,j};inner++;
                }
                VERIFY_DYADIC(sum,"geometry.edge_partition",box.depth[b]);
            }
        }
        diag42::here.cell=-1;
        first[n]=next;
        EXACT("geometry.bidirectional",inner%2,0);
        VERIFY_DYADIC(area,"geometry.total_area",0);
        EXACT("geometry.contact_count",next,outer+inner);
        for(int q=0;q<4;q++){
            diag42::here.side=q;
            VERIFY_DYADIC(span[q],"geometry.wall_total",0);
        }
        diag42::here.side=-1;
    }
    void start(U salt){
        n=1;frac=0;rng=mix(salt^0x44e30000u);
        z[0]=Tile{Box::root_box(),Vec{}};
        graph();EXACT("birth.outer",outer,4);EXACT("birth.inner",inner,0);
    }
    bool same(const Tissue& t,bool fixed=false)const{
        if(n!=t.n||rng!=t.rng||outer!=t.outer||inner!=t.inner||(!fixed&&frac!=t.frac))return false;
        for(int i=0;i<n;i++){
            if(!z[i].rect.same(t.z[i].rect))return false;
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
        diag42::here.cell=i;diag42::here.side=axis;
        HARD_COMPARE("split.storage",n,<,CAP);
        HARD_COMPARE("split.axis_lower",axis,>=,0);
        HARD_COMPARE("split.axis_upper",axis,<,2);
        auto& r=z[i].rect;
        int b=axis^1;
        HARD_COMPARE("split.long_edge",r.depth[axis],<=,r.depth[b]);
        if(r.depth[axis]>=128){stats.geom++;EXACT("geom_limit_hits",stats.geom,0);}
        HARD_COMPARE("split.positive_width",r.lo[axis],<,r.hi[axis]);
        const U128 mid=r.lo[axis]+((r.hi[axis]-r.lo[axis])>>1);
        HARD_COMPARE("split.safe_increment",mid,<,r.hi[axis]);
        int di=2,do_=int(r.lo[b]==0)+int(r.hi[b]==LAST);
        for(int j=0;j<n;j++){
            const auto& other=z[j].rect;
            if(r.adjacent(other,b)&&other.lo[axis]<=mid&&mid<other.hi[axis])di+=2;
        }
        int cost=SPLIT+AXON*pos(di)+TERMINAL*pos(do_);
        if(stock<=bill+cost)return;
        bill+=cost;stats.split+=SPLIT;stats.axon+=AXON*di;stats.terminal+=TERMINAL*do_;
        outer+=do_;inner+=di;
        r.depth[axis]++;
        z[n]=z[i];z[n].rect.lo[axis]=mid+1;r.hi[axis]=mid;n++;
    }
    struct Request {int cell,axis;};
    inline Motor update(const Network& net,const Vec* sample,float e,float f,int stock,int cap,
                        bool frozen,int& bill,Meter& stats,Readout* read=nullptr,double* gtrace=nullptr,Vec* plus_trace=nullptr){
        HARD_COMPARE("live.cells",n,>,0);HARD_COMPARE("live.cap",n,<=,cap);
        HARD_COMPARE("live.limit",cap,<=,CAP);HARD_COMPARE("live.stock",stock,>,0);
        int cost=frac+n+9*outer+4*inner;
        bill=cost/2048;frac=cost%2048;
        stats.maint+=bill;stats.exterior+=outer;stats.interior+=inner;stats.cells+=n;
        stats.active_bytes+=offsetof(Tissue,z)+n*sizeof(Tile);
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
            if(gtrace)gtrace[i]=growth/box.perimeter();
            if(plus_trace)plus_trace[i]=plus[i];
            if(!frozen && growth>0){
                int dx=box.depth[0],dy=box.depth[1];
                if(std::min(dx,dy)>=128){
                    diag42::here.cell=i;stats.geom++;EXACT("geom_limit_hits",stats.geom,0);
                }
                int axis=dx==dy?(sides[0]==sides[1]?int(roll(rng)&1u):int(sides[1]>sides[0])):int(dy<dx);
                req[nr++]={i,axis};
            }
        }
        Motor u{};int raw[4],v[4],s2=0;
        for(int q=0;q<4;q++){
            raw[q]=int(16000.0*act.A[q]);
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
            graph();EXACT("split.outer_delta",outer,out);EXACT("split.inner_delta",inner,in);
        }
        diag42::here.cell=diag42::here.side=-1;
        EXACT("geom_limit_hits",stats.geom,0);
        HARD_COMPARE("local.bill",bill,>=,0);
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

