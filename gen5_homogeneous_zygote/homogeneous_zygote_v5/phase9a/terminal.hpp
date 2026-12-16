#pragma once
#include "base.hpp"
namespace tide {
// A peripheral neuromuscular crossbar. Each contact has a private signed
// three-factor trace plus an axonal delay line of signed stretch correlations.
// Relabelling a pin also relabels its contacts and its noise process.
constexpr int INPUTS=24, OUTPUTS=6, TAPS=8;
struct Crossing {
    I eligibility, efficacy;
    I lag[TAPS];
};
struct Junction {
    Crossing contact[INPUTS][OUTPUTS];
    I last[INPUTS], drive[OUTPUTS], impulses[OUTPUTS][TAPS];
    I oldnet;
    U noise[OUTPUTS];
};
HD void innervate(Junction& p,U seed){
    p=Junction{};
    for(int j=0;j<OUTPUTS;j++)p.noise[j]=mix(seed+U(12013*j+13));
    for(int i=0;i<INPUTS;i++)for(int j=0;j<OUTPUTS;j++) p.contact[i][j].efficacy=int(mix(seed+U(8621*i+73*j))%4051)-2025;
}
HD int response(Crossing& c,int dv,const I* axon,int teacher,int rate,bool live){
    // The terminal has no delay, polarity, axis, task or permutation labels.
    // Coincidence of increments rejects sustained tension. Finite conduction
    // segments retain their own noisy receptor/efference covariance.
    int resonant=0;
    for(int t=0;t<TAPS;t++){
        int prev=c.lag[t],v=axon[t];
        int step=2*dv*v*128/(sq(dv)+sq(v)+64);
        int a=prev+(step*16-prev)/7;
        if(live)c.lag[t]=a;else a=prev;
        resonant=ab(a)>ab(resonant)?a:resonant;
    }
    if(live){
        int update=teacher*c.eligibility*rate/131072;
        c.efficacy=bound((c.efficacy*91)/92+update,4096);
    }
    int sqr=sq(resonant)/2048;
    int amplitude=sq(sqr)/2048;
    return resonant*amplitude/2048;
}
// x and spindle are homologous signed local potentials. A passive lead need
// not provide any stretch information. Motor noise is private, zero mean.
HD void route(Junction& p,const int8_t* g,int ni,int no,const int* x,
              const int* spindle,int teacher,bool live,int* cmd) {
    int adv=bound(teacher-p.oldnet,224);
    p.oldnet=bound(teacher,2048);
    int out[OUTPUTS]={},norms[OUTPUTS]={},wage[OUTPUTS]={};
    int rate=36+g[80]/6;
    for(int i=0;i<ni;i++){
        int dv=spindle[i]-p.last[i];p.last[i]=spindle[i];
        for(int j=0;j<no;j++){
            auto& c=p.contact[i][j];
            int a=response(c,dv,p.impulses[j],adv,rate,live);
            out[j]+=a*x[i]; norms[j]+=ab(a);
            wage[j]+=c.efficacy*x[i];
        }
    }
    for(int j=0;j<no;j++){
        int conductance=norms[j];
        // The port noise is an oriented perturbation, not a polarity label.
        // A passive reversal conjugates the same sample path, including noise.
        U h=p.noise[j]+=0x3c6ef372U;
        int q=((mix(h>>1)^h)&1u)?1:-1;
        int eps=(231+g[81]/3)*96/(96+conductance)+19;
        int action=out[j]/hi(432+g[95],conductance)+bound(wage[j]/(1536+g[94]),800)*48/(48+conductance);
        int u=bound(action+q*eps,1024);
        for(int i=0;i<ni;i++)p.contact[i][j].eligibility=live?q*x[i]:0;
        for(int l=TAPS-1;l>0;l--)p.impulses[j][l]=p.impulses[j][l-1];
        p.impulses[j][0]=u-p.drive[j]; p.drive[j]=u;
        cmd[j]=u;
    }
}
}
