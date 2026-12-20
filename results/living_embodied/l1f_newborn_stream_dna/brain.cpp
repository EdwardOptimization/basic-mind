#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
using namespace std;
constexpr int N=72, M=8*N;
double sig(double x){return .5+.5*tanh(.5*x);}
double sat(double x){return x/sqrt(1+x*x);}

struct Brain {
    double g[40], w[M]{}, fast[M]{}, slow[M]{}, lag[M]{}, pre[N]{}, noise[8]{}, post[8]{};
    double phase[3]{}, hist[16]{}, base=0, trend=0, shock=0, filt=0;
    int mode;
    Brain(const float* dna, int m, const double* phi): mode(m) {
        copy(dna,dna+40,g);copy(phi,phi+3,phase);
    }
    void features(const float* o) {
        // Multi-rate spinal oscillators. No mapping from phase to a particular leg.
        const double freq[3]={1.35,2.55,4.1};
        double z=o[24],c=o[35],s=o[36], rhythm[6];
        for(int k=0;k<3;++k){
            phase[k]+=.12566370614359173*freq[k]*(1+.09*tanh(o[31]));
            rhythm[2*k]=cos(phase[k]);rhythm[2*k+1]=sin(phase[k]);
        }
        for(int i=0;i<16;i++)hist[i]+=.32*(o[i]-hist[i]);
        // Paired rectified vestibular projections with mixed proprioception.
        for(int i=0;i<2;i++){
            double* p=pre+36*i;
            double a=max(0.,(2*i-1)*z+.15*o[25+i]);
            p[0]=a;p[1]=a*c;p[2]=a*s;p[3]=a*o[25];p[4]=a*o[26];p[5]=a*o[30];
            for(int j=0;j<6;j++){
                double v=a*rhythm[j]*(mode==1?.18:1.25);
                p[6+3*j]=v;p[7+3*j]=v*c;p[8+3*j]=v*s;
            }
            for(int j=0;j<12;j++){
                int b=(j*7+3)%16;
                double x=hist[b]+.7*o[(b+7)%16]-.4*o[(b+3)%24]+.38*(j%2?c:s);
                p[24+j]=a*max(0.,x-.13)*(mode==1?3.:.7);
            }
        }
        double ss=.1;for(double x:pre)ss+=x*x;
        for(double& x:pre)x/=sqrt(ss);
    }
    // Same synapse kernel for production and mathematical counterfactuals.
    double local(double &f,double &l,double &h,double stimulus,double weight,double err,const double *k) {
        f+=k[0]*(stimulus-f);
        h+=k[1]*(f-h);
        l+=k[2]*(h-l);
        double e=k[3]*f+k[4]*h+k[5]*l+k[6]*f*l*h;
        double r=err*err, q=e*e, u=weight*weight;
        double gain=k[7]+k[8]*sat(k[9]*q+k[10]*r+k[11]*u+k[12])
                   +k[13]*sat(k[14]*q+k[15]*r+k[16]*u+k[17]);
        return k[18]*err*sat(e*k[19])*gain;
    }
    void coef(double *k){
        k[0]=.04+.95*sig(g[0]);k[1]=.02+.78*sig(g[1]-1);
        k[2]=.003+.26*sig(g[2]-1);
        k[3]=.25+g[3]; k[4]=1+g[4]; k[5]=g[5]-.25; k[6]=4*g[6];
        k[7]=1+g[7];k[8]=g[8];k[9]=80*g[9];k[10]=4*g[10];k[11]=g[11];k[12]=g[12];
        k[13]=g[13];k[14]=80*g[14];k[15]=4*g[15];k[16]=g[16];k[17]=g[17];
        k[18]=.0005+.095*sig(1.8*g[18]-1.6);k[19]=1+18*sig(g[19]-.5);
    }
    void step(const float *o,double v,const double *rnd,int learn,double *act,double *diag) {
        double err=tanh((1+18*sig(g[20]-1))*(v-base));
        base+=(.002+.3*sig(g[21]-1.6))*(v-base);
        trend+=(.0004+.024*sig(g[22]-1.5))*(v-trend);
        filt+=.085*(v-filt);
        shock+=(.003+.11*sig(g[23]-1))*(abs(v-filt)-shock);
        double t=tanh(7*trend),r=tanh(6*shock),d=tanh(5*(filt-trend));
        double y=tanh(g[24]+g[25]*t+g[26]*r+g[27]*d);
        double b=tanh(g[28]+g[29]*t+g[30]*r+g[31]*d);
        double sigma=.035+(mode==2?2.7:1.12)*sig(g[32]-.15+(g[33]-1.1)*t+g[34]*y+g[35]*b);
        double tau=.85+27*sig(g[36]-1.3+g[37]*t+g[38]*y+g[39]*b);
        double rho=exp(-1/tau), inn=sqrt(1-rho*rho), k[20];coef(k);
        double dw2=0, w2=0,mu2=0;
        if(learn)for(int n=0;n<M;n++){
            double dw=local(fast[n],slow[n],lag[n],pre[n%N]*post[n/N],w[n],err,k);
            w[n]=clamp(w[n]+dw,-3.,3.);dw2+=dw*dw;w2+=w[n]*w[n];
        }
        features(o);
        for(int i=0;i<8;i++){
            double mu=0;
            for(int j=0;j<N;j++)mu+=w[i*N+j]*pre[j];
            noise[i]=rho*noise[i]+inn*rnd[i];
            post[i]=noise[i]*(1-tanh(mu)*tanh(mu));
            act[i]=tanh(mu+sigma*noise[i]);mu2+=mu*mu;
        }
        diag[0]=sigma;diag[1]=tau;diag[2]=sqrt(mu2);diag[3]=sqrt(w2);diag[4]=sqrt(dw2);diag[5]=err;
    }
};
extern "C" {
Brain *make(const float*g,int m,const double*p){return new Brain(g,m,p);}
void release(Brain*b){delete b;}
void tick(Brain*b,const float*o,double v,const double*x,int learn,double*a,double*diag){b->step(o,v,x,learn,a,diag);}
void check(Brain*b,double*x,double*out){
    double k[20], f=x[0],l=x[1],h=x[2];b->coef(k);
    out[3]=b->local(f,l,h,x[3],x[4],x[5],k);out[0]=f;out[1]=l;out[2]=h;
}
}
