#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <immintrin.h>
#include <vector>
#include <memory>
#include <string>
#include <omp.h>
#include <unistd.h>
using std::min;
using std::max;
thread_local int slot=-1,world=-1,demo_id=-1,query_id=-1,tick_id=-1;
#define CHECK(cond) do { if(!(cond)) { std::fprintf(stderr,"slice=%d world=%d demo=%d query=%d tick=%d %s:%d %s\n",slot,world,demo_id,query_id,tick_id,__FILE__,__LINE__,#cond); std::fflush(stderr); std::abort(); } } while(false)
static inline double clip(double a,double m=1.) {return min(m,max(-m,a));}
struct Public {
    double s[2][4],ctx[2],contact[2],e,f;
};
struct CellState { double x[36][10]{}; };
struct alignas(64) Work {
    double in[72][40],h[72][56],z[72][48],y[72][16];
};
// Layout in the file is W[out,in] followed by b[out] for each layer.
// Transpose once. The output padding only occupies the five unused SIMD lanes.
template<int I,int O> struct alignas(64) Layer {
    static constexpr int P=(O+7)/8*8;
    double kernel[I][P]{},b[P]{};
    void load(const int8_t*& cur) {
        for(int j=0;j<O;++j)for(int h=0;h<I;++h)kernel[h][j]=*cur++/16.;
        for(int j=0;j<O;++j)b[j]=*cur++/16.;
    }
    template<int R,bool ReLU> __attribute__((noinline)) void apply(
        int rows,const double (* __restrict__ x)[I],double (* __restrict__ y)[P]) const {
        constexpr int groups=P/8;
        for(int a=0;a<rows;a+=R) {
            __m512d accum[R][groups];
            #pragma GCC unroll 4
            for(int r=0;r<R;++r) {
                #pragma GCC unroll 7
                for(int g=0;g<groups;++g)accum[r][g]=_mm512_load_pd(b+g*8);
            }
            for(int i=0;i<I;++i) {
                #pragma GCC unroll 7
                for(int g=0;g<groups;++g) {
                    const __m512d u=_mm512_load_pd(kernel[i]+g*8);
                    #pragma GCC unroll 4
                    for(int r=0;r<R;++r)
                        accum[r][g]=_mm512_fmadd_pd(_mm512_set1_pd(x[a+r][i]),u,accum[r][g]);
                }
            }
            #pragma GCC unroll 4
            for(int r=0;r<R;++r) {
                #pragma GCC unroll 7
                for(int g=0;g<groups;++g) {
                    __m512d v=accum[r][g];
                    if constexpr(ReLU)v=_mm512_max_pd(_mm512_setzero_pd(),v);
                    _mm512_store_pd(y[a+r]+8*g,v);
                }
            }
        }
    }
};
struct Program {
    Layer<40,56> a;
    Layer<56,48> b;
    Layer<48,11> c;
    void load(const int8_t* raw) {
        const int8_t* cur=raw;
        a.load(cur);b.load(cur);c.load(cur);
        CHECK(cur==raw+5571);
    }
    template<int R> void forward(Work& w,int rows) const {
        a.apply<R,true>(rows,w.in,w.h);
        b.apply<R,true>(rows,w.h,w.z);
        c.apply<R,false>(rows,w.z,w.y);
    }
};
struct Grid {
    int n,neighbor[36][4];
    explicit Grid(int cells):n(cells) {
        int k=int(std::sqrt(cells));
        CHECK(k*k==n && k>0 && k<=6);
        for(int i=0;i<n;++i) {
            neighbor[i][0]=i%k?i-1:-1;
            neighbor[i][1]=(i%k==k-1)?-1:i+1;
            neighbor[i][2]=(i<k)?-1:i-k;
            neighbor[i][3]=(i>=n-k)?-1:i+k;
        }
    }
};
inline double local(CellState& state,const Grid& grid,const Program& net,Work& w,const Public& in,
                    double* readout=nullptr) {
    for(int i=0;i<grid.n;++i) {
        double* a=w.in[2*i];
        std::memcpy(a,state.x[i],80);
        for(int d=0;d<4;++d) {
            int j=grid.neighbor[i][d];
            if(j<0)std::memset(a+10+4*d,0,32);
            else std::memcpy(a+10+4*d,state.x[j]+5,32);
            a[26+d]=(j<0);
        }
        std::memcpy(w.in[2*i+1],a,30*8);
        for(int q=0;q<2;++q) {
            double* p=w.in[2*i+q];
            std::memcpy(p+30,in.s[q],32);
            p[34]=in.ctx[0];p[35]=in.ctx[1];p[36]=2*q-1;
            p[37]=in.contact[q];p[38]=in.e;p[39]=in.f;
        }
    }
    if(grid.n%2==0)net.forward<4>(w,2*grid.n);
    else net.forward<2>(w,2*grid.n);
    double left=0,right=0;
    for(int i=0;i<grid.n;++i) {
        double *l=w.y[2*i],*r=w.y[2*i+1];
        for(int j=0;j<10;++j)state.x[i][j]=clip(state.x[i][j]+.5*(l[j]+r[j]));
        left+=clip(l[10],8.);right+=clip(r[10],8.);
    }
    left/=grid.n;right/=grid.n;
    if(readout) {readout[0]=left;readout[1]=right;}
    return right-left;
}

