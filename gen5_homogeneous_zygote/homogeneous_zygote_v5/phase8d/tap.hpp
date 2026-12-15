#pragma once
#include "../phase8c/kernel.hpp"
namespace tide {
struct Terminals{int volts[M_UNITS][M];int count;};
HD Motor observed(Terminals& tap,Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    exchange(p,cut);
    int net=bound(de+p.internal_cost-p.flow_ema/32,2048),n=p.n,echo=0;
    p.flow_ema+=bound(net,128);
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        integrate(p.z[i],g,p,f,net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];int x[M];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
            x[k]=c.s[k];
        }
        if(c.no){
            int a[M]={},m=0;
            int ref=(x[0]+x[1]+x[2]+x[3])/4;
            for(int k=0;k<M;k++)x[k]-=ref;
            send(c.out,g,x,c.activity,echo,net,c.dend,cut,a,m,(1<<20)/(c.last_ca+17));c.ca_max=hi(c.ca_max,c.out.trace);
            for(int k=0;k<M;k++){
                int j=c.quad[k];j=wire?wire->out[j]:j;
                sum[j]+=a[k]+m*g[78]/128;
                tap.volts[tap.count][j]=a[k]+m*g[78]/128;
            }
            ++tap.count;
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=(sum[k]/hi(1,p.muscular))*(224+g[77])/3072+p.copy.lane[k]*g[79]/256;
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,405+g[6]/3);
    // An instantaneous vector transfer, with a lifelong genetic force limit.
    const int scale0=hi(lim,root(s2+sq(780)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    develop(p,g,cap,net,stock,level,bill);
    p.internal_cost=bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
}
