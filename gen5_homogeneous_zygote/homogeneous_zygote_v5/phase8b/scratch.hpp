#pragma once
// Separate conventional target-dimensional two-point ES. No gradient library,
// elite demonstrations, extra simulator probes or resets on adverse outcomes.
#include <cmath>
namespace scratch {
template<int S,int A> struct Search {
    double theta[A][S+1]{},eps[A][S+1]{};
    unsigned key;
    int ns,na,prior=0;
    double rand01(){key=germ::mix(key+71633u);return (key+.5)/4294967296.;}
    double normal(){return std::sqrt(-2*std::log(rand01()))*std::cos(6.283185307179586*rand01());}
    void birth(int in,int out,unsigned seed){
        ns=in; na=out; key=seed;
        for(int i=0;i<na;++i) for(int j=0;j<=ns;++j)theta[i][j]=.035*normal();
    }
    void explore(int trial){
        if(!(trial&1))for(int i=0;i<na;++i)for(int j=0;j<=ns;++j)eps[i][j]=normal();
    }
    void act(const int *sample,int trial,int *a)const{
        double sigma=(trial&1)?-.16:.16;
        for(int i=0;i<na;++i){
            double sum=0.,norm=1.;
            for(int j=0;j<=ns;++j){
                double x=j==ns?1.:sample[j]/1024.;
                sum+=(theta[i][j]+sigma*eps[i][j])*x; norm+=x*x;
            }
            a[i]=int(std::lrint(1024.*std::tanh(sum/std::sqrt(norm*.5))));
        }
    }
    void settle(int trial,int net){
        if(trial&1) {
            double scale=.098*std::tanh(double(prior-net)/2304.);
            for(int i=0;i<na;++i)for(int j=0;j<=ns;++j)
                theta[i][j]=.998*theta[i][j]+scale*eps[i][j];
        }
        prior=net;
    }
};
}
