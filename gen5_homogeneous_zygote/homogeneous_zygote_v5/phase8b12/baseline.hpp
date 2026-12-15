#pragma once
#include "probes.hpp"
// Evaluation-only linear Gaussian score-function policy, reset on every birth.
// Public inflow and 96 scalar inputs. No class, position or world key features.
namespace tide {
struct Online {
    double w[MUS][D*K+1], e[MUS][D*K+1],mean;
    U random;
    Motor act(const Sense& f,int delta){
        double x[D*K+1]={};
        for(int i=0;i<D*K;i++)x[i]=f.x[i/K][i%K]/1024.;
        x[D*K]=1;
        Motor y{};
        double adv=bound(delta-int(mean),2000)/1000.;
        mean+=(delta-mean)*.04;
        for(int i=0;i<MUS;i++){
            double mu=0;
            for(int j=0;j<=D*K;j++){
                w[i][j]+=0.018*adv*e[i][j];
                mu+=x[j]*w[i][j];
            }
            double noise=0;
            for(int j=0;j<12;j++)noise+=((roll(random)>>8)+.5)/16777216.-.5;
            for(int j=0;j<=D*K;j++)e[i][j]=.92*e[i][j]+noise*x[j];
            y.lane[i]=bound(int(mu*512+noise*124),1024);
        }
        return y;
    }
};
}
