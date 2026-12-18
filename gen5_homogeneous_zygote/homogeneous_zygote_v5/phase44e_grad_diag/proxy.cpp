// CPU implementation of the regular-geometry PyTorch autograd function.
// No geometry search, teacher label, direction, or evaluation code enters here.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <omp.h>
extern "C" __m256 _ZGVdN8v_expf(__m256);
namespace {
using V=__m256;
using Wide=__m512;
inline V fill(float a){return _mm256_set1_ps(a);}
inline Wide all(float a){return _mm512_set1_ps(a);}
inline V read(const float* a){return _mm256_loadu_ps(a);}
inline void write(float* a,V v){_mm256_storeu_ps(a,v);}
constexpr int T=108;
struct Grid {
    int n,start,parent[16],neighbor[16][4];
    double len[4],P;
};
struct Schedule {
    Grid g[T];int size=0,reg=0,stim=0;
    explicit Schedule(bool one){
        int nx=1,ny=1;
        for(int t=0;t<T;t++){
            int ox=nx,oy=ny;
            if(!one&&t>=1&&t<=4){if(t&1)nx*=2;else ny*=2;}
            auto& a=g[t];a.n=nx*ny;a.start=size;size+=a.n;
            if(t<4||t>=96)reg+=a.n;
            if(t<96)stim+=a.n;
            for(int q=0;q<4;q++)a.len[q]=1./((q&1)?nx:ny);
            a.P=2*(a.len[0]+a.len[1]);
            for(int i=0;i<a.n;i++){
                int x=i/ny,y=i%ny;
                a.parent[i]=(x*ox/nx)*oy+(y*oy/ny);
                int* p=a.neighbor[i];p[0]=x+1<nx?i+ny:-1;p[1]=y+1<ny?i+1:-1;
                p[2]=x?i-ny:-1;p[3]=y?i-1:-1;
            }
        }
    }
};
struct Weights {
    V w1[22],w2t[10];Wide w2[9],w1t[8];
    explicit Weights(const float* w){
        for(int j=0;j<22;j++){
            float tmp[8];for(int i=0;i<8;i++)tmp[i]=w[i*22+j];
            w1[j]=read(tmp);
        }
        for(int i=0;i<8;i++)w1t[i]=_mm512_loadu_ps(w+i*22);
        w+=176;
        for(int j=0;j<9;j++){
            float tmp[16]={};for(int i=0;i<10;i++)tmp[i]=w[i*9+j];
            w2[j]=_mm512_loadu_ps(tmp);
        }
        for(int i=0;i<10;i++)w2t[i]=read(w+i*9);
    }
};
struct Tape {
    float x[8],pre[8],h[4][8],der[4][8],a[4],g;
};
static_assert(sizeof(Tape)==85*4);
struct Sample {float y[4][8],e,f;};
struct Out {float A[12][4],avg[8],sat,grow,abs_x,min_g;};
static_assert(sizeof(Sample)==34*4&&sizeof(Out)==60*4);
inline V activate(V z,float alpha,float* slope){
    V relu=_mm256_max_ps(z,V{});
    V dr=_mm256_and_ps(fill(1),_mm256_cmp_ps(z,V{},_CMP_GT_OQ));
    if(alpha==1.f){write(slope,dr);return relu;}
    V sig=fill(1)/(fill(1)+_ZGVdN8v_expf(fill(-4)*z));
    V sw=z*sig;
    write(slope,fill(1-alpha)*(sig+fill(4)*sw*(fill(1)-sig))+fill(alpha)*dr);
    return fill(1-alpha)*sw+fill(alpha)*relu;
}
inline void forward(const Weights& w,const Schedule& sch,const Sample* data,float alpha,Tape* tape,Out& out,float* debug){
    double sat=0,grow=0,sx=0;float ming=INFINITY;
    V after[16]={};
    for(int t=0;t<T;t++){
        const auto& a=sch.g[t];const auto& s=data[t];
        Tape* row=tape+a.start;
        for(int i=0;i<a.n;i++)write(row[i].x,after[a.parent[i]]);
        double A[4]={};V avg={};
        for(int i=0;i<a.n;i++){
            Tape& m=row[i];V z={};
#pragma GCC unroll 8
            for(int j=0;j<8;j++)z+=w.w1[j]*fill(m.x[j]);
            __m512d sum={};double g=0.;
            for(int q=0;q<4;q++){
                int k=a.neighbor[i][q];const float* y=k<0?s.y[q]:row[k].x;
                V h=z;
#pragma GCC unroll 8
                for(int j=0;j<8;j++)h+=w.w1[j+8]*fill(y[j]);
                h=q<2?h+w.w1[16+(q&1)]:h-w.w1[16+(q&1)];
                if(k<0)h+=w.w1[18];
                h+=w.w1[19]*fill(s.e);h+=w.w1[20]*fill(s.f);h+=w.w1[21];
                write(m.h[q],activate(h,alpha,m.der[q]));
                Wide result={};
#pragma GCC unroll 8
                for(int j=0;j<8;j++)result+=w.w2[j]*all(m.h[q][j]);
                result+=w.w2[8];
                sum+=_mm512_cvtps_pd(_mm512_castps512_ps256(result))*_mm512_set1_pd(a.len[q]);
                m.a[q]=result[8];g+=a.len[q]*result[9];
                if(k<0)A[q]+=a.len[q]*std::clamp(result[8],-1.f,1.f);
            }
            m.g=float(g/a.P);
            if(t<4||t>=96){grow+=std::max(0.f,.5f-m.g);ming=std::min(ming,m.g);}
            const __m512d pre=_mm512_cvtps_pd(read(m.x))+sum/_mm512_set1_pd(a.P);
            write(m.pre,_mm512_cvtpd_ps(pre));
            after[i]=_mm512_cvtpd_ps(_mm512_min_pd(_mm512_set1_pd(1.),_mm512_max_pd(_mm512_set1_pd(-1.),pre)));
            if(t==95)avg+=after[i];
            if(debug){write(debug+152*t+i*8,after[i]);debug[152*t+132+i]=m.g;}
            if(t<96)for(int j=0;j<8;j++){
                float over=std::max(0.f,std::abs(m.pre[j])-.85f);
                sat+=double(over)*over;sx+=std::abs(after[i][j]);
            }
        }
        if(t==95)write(out.avg,avg/fill(float(a.n)));
        for(int q=0;q<4;q++){
            if(t>=96)out.A[t-96][q]=float(A[q]);
            if(debug)debug[152*t+128+q]=float(A[q]);
        }
    }
    out.sat=float(sat/(8*sch.stim));out.grow=float(grow/sch.reg);out.abs_x=float(sx/(8*sch.stim));out.min_g=ming;
}
inline void backward(const Weights& w,const Schedule& sch,const Sample* data,const Tape* tape,const Out& dy,float* dw){
    V carry[16]={},g1[22]={};Wide g2[9]={};
    const V zero={},ones=fill(1),minus=fill(-1),sat=fill(2.f*dy.sat/(8*sch.stim));
    const float gscale=-dy.grow/sch.reg;
    for(int t=T-1;t>=0;t--){
        const auto& a=sch.g[t];const auto& s=data[t];const Tape* row=tape+a.start;
        V grad[16]={};
        for(int i=0;i<a.n;i++){
            const Tape& m=row[i];V d=carry[i];
            if(t==95)d+=read(dy.avg)/fill(float(a.n));
            V pre=read(m.pre);
            V direct=_mm256_and_ps(d,_mm256_and_ps(_mm256_cmp_ps(pre,minus,_CMP_GE_OQ),_mm256_cmp_ps(pre,ones,_CMP_LE_OQ)));
            if(t<96)direct+=sat*(_mm256_max_ps(pre-fill(.85f),zero)+_mm256_min_ps(pre+fill(.85f),zero));
            grad[i]+=direct;
            const float gg=((t<4||t>=96)&&m.g<.5f)?gscale:0.f;
            V dself={};
            for(int q=0;q<4;q++){
                const int k=a.neighbor[i][q];const float* y=k<0?s.y[q]:row[k].x;
                float fraction=float(a.len[q]/a.P);
                float da=(k<0&&t>=96&&std::abs(m.a[q])<=1.f)?float(a.len[q])*dy.A[t-96][q]:0.f;
                float dg=gg*fraction;
                alignas(64) float v[16]={};
                write(v,direct*fill(fraction));v[8]=da;v[9]=dg;
                Wide dv=_mm512_load_ps(v);V dh={};
#pragma GCC unroll 8
                for(int j=0;j<8;j++)g2[j]+=dv*all(m.h[q][j]);
                g2[8]+=dv;
#pragma GCC unroll 10
                for(int j=0;j<10;j++)dh+=w.w2t[j]*fill(v[j]);
                V dz=dh*read(m.der[q]);dself+=dz;
#pragma GCC unroll 8
                for(int j=0;j<8;j++)g1[8+j]+=dz*fill(y[j]);
                g1[16+(q&1)]+=q<2?dz:zero-dz;
                if(k<0)g1[18]+=dz;
                alignas(32) float diff[8];write(diff,dz);Wide both={};
#pragma GCC unroll 8
                for(int j=0;j<8;j++)both+=w.w1t[j]*all(diff[j]);
                grad[i]+=_mm512_castps512_ps256(both);
                if(k>=0)grad[k]+=_mm512_extractf32x8_ps(both,1);
            }
#pragma GCC unroll 8
            for(int j=0;j<8;j++)g1[j]+=dself*fill(m.x[j]);
            g1[19]+=dself*fill(s.e);g1[20]+=dself*fill(s.f);g1[21]+=dself;
        }
        for(int i=0;i<a.n;i++)carry[i]=zero;
        for(int i=0;i<a.n;i++)carry[a.parent[i]]+=grad[i];
    }
    for(int i=0;i<8;i++)for(int j=0;j<22;j++)dw[i*22+j]=g1[j][i];
    for(int i=0;i<10;i++)for(int j=0;j<9;j++)dw[176+i*9+j]=g2[j][i];
}
}
extern "C" int propagate(int reverse,int K,int B,int one,float alpha,const float* weights,const Sample* samples,Tape* tape,
                         Out* values,float* dw,float* debug){
    if(K<1||K>6||B<1||B>240||B%2||omp_get_dynamic())return -1;
    const Schedule sch(one);int workers=0;
#pragma omp parallel num_threads(2*K)
    {
#pragma omp single
        workers=omp_get_num_threads();
#pragma omp for schedule(static,1)
        for(int half=0;half<2*K;half++){
            const int c=half/2;
            const Weights w(weights+266*c);
            for(int b=(half%2)*B/2;b<(1+half%2)*B/2;b++){
                const int i=c*B+b;
                if(reverse)backward(w,sch,samples+b*T,tape+i*sch.size,values[i],dw+i*266);
                else forward(w,sch,samples+b*T,alpha,tape+i*sch.size,values[i],debug?debug+i*T*152:nullptr);
            }
        }
    }
    return workers==2*K?sch.size:-2;
}
