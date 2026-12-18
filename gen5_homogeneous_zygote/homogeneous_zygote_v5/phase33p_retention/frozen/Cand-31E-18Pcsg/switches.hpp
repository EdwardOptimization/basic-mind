#pragma once
#include "match.hpp"
namespace tide {
struct Flags{bool mute_hidden,freeze_weights,freeze_topology,neutral_enthalpy;};
HD void probe_contacts(const Flags& opt,Edge& e,const int* x,const int* aff,const I* post,
              int* drive,int* ac,const int8_t* g,int chem,int rate,int cut,int gain=0){
    int total=1;
    for(int j=0;j<4;j++)total+=sq(aff[j]);
    int plastic=cut==NoValue?0:chem;
    int quiet=16+(128+int(g[67]));
    int mod=lo(256,quiet+ab(plastic)/512);
    int step=int(L(rate)*mod*4096/(65536+total));
    int residual[4];
    for(int i=0;i<4;i++){
        int a=0,y=0;
        for(int j=0;j<4;j++){
            int w=e.weight[i*4+j];
            a+=w*x[j];y+=w*aff[j];
        }
        // The receptor and the motor are single junctions. Distributed
        // dendrites return signed Q8 currents to one somatic accumulator.
        if(gain){drive[i]+=gain*a;ac[i]+=gain*y;}
        else {drive[i]+=a/256;ac[i]+=y/256;}
        residual[i]=cut==NoAssoc?0:bound(int(post[i])-y/256,1024)*step;
    }
    if(opt.freeze_weights || cut==Fixed)return;
    // max |step * err * aff| <= 334 * 2048 * 1024 by AM-GM
#ifndef __CUDACC__
#pragma GCC ivdep
#endif
    for(int b=0;b<16;b++){
        int j=b%4,i=b/4;
        // Q3 eligibility, residual retained before a single reduction.
        // 3/2048 = 8 * 48 / (256 * 1024). Preserve the old physical units.
        int raw=bound(x[j]*int(post[i]),1048576);
        int q=e.elig[b]*(208+g[26]/10)*8+3*raw+e.phase_rem[b];
        int delta=residual[i]*aff[j]/256+e.rem[b]+int(L(plastic)*e.elig[b]*(16+(128+int(g[66]))/2)/524288);
        int v=e.weight[b]+delta/16384;
        e.rem[b]=I(ab(v)<352?delta%16384:0);
        e.weight[b]=I(bound(v,352));
        e.elig[b]=I(bound(q/2048,16384));
        e.phase_rem[b]=I(q%2048);
    }
}
HD void probe_integrate(const Flags& opt,Cell& c,const int8_t* g,Pool& p,const Sense& f,int net,int cut,I* next,int echo,int level,const Wiring* wire){
    int a[M]={},ac[M]={},z[M]={};
    int teacher=bound(net+net*ab(net)/128,1536);
    int chem=teacher*(128+g[15]);
    if(c.na){
        Edge& e=c.aff;
        int v[4],x[4],r[4],dc=0;
        for(int j=0;j<4;j++){
            int k=(e.src/16)*K+16*j+(e.src&15);
            v[j]=channel(f,k,wire);
            dc+=v[j];
        }
        dc/=4;
        for(int j=0;j<4;j++){
            int diff=v[j]-dc;
            x[j]=bound(dc*int(g[0])/32+diff*(96+int(g[3])/2)/32,2048);
            r[j]=bound(diff,1024);
        }
        probe_contacts(opt,e,x,r,c.s,a,ac,g,chem,4+(128+int(g[8])),cut);
    }
    int shunt=0,shunt_sum=0,conduct_sum=0,active_deg=0,z_sum[M]={},routed_sum[M]={};
    int degree=cut==Isolate?0:c.degree;
    for(int j=0;j<degree;j++){
        Edge& e=c.in[j];const Cell& b=p.z[e.src];
        if((opt.mute_hidden||cut==Silent) && !b.na && !b.no)continue;
        int x[4],r[4];
        for(int k=0;k<4;k++){x[k]=b.s[k];r[k]=b.ac[k];}
        int conduct=0;for(int v=0;v<16;v++)conduct+=ab(e.weight[v]);conduct/=4;
        int sh=lo(256,b.activity*12)*conduct/(64+conduct);
        conduct_sum+=conduct;shunt_sum+=sh;++active_deg;
        probe_contacts(opt,e,x,r,c.s,z_sum,routed_sum,g,chem,4+(128+int(g[10])),cut,1);
    }
    int rec_num=32+2*pos(int(g[12]));
    if(active_deg>0){
        shunt=shunt_sum*32/(48+conduct_sum);
        for(int k=0;k<M;k++){
            z[k]=reduce_current(int(L(z_sum[k])*rec_num/(48+conduct_sum)),c.charge[k]);
            ac[k]+=reduce_current(int(L(routed_sum[k])*rec_num/(48+conduct_sum)),c.axial[k]);
        }
    }
    int act=0,wide=0;for(int k=0;k<4;k++)wide=hi(wide,ab(a[k]+z[k]));
    for(int k=0;k<4;k++){
        int q=(a[k]+z[k]*(128+g[62]/8)/128)*1890/hi(1890,wide);
        int raw=g[30]+c.noise*int(g[34])/192+(g[31]*c.s[k]+g[32]*q+g[33]*c.dend+g[34]*c.noise+g[35]*net+g[36]*c.activity+g[64]*level)/4096;
        int h=128+bound(raw,127);
        c.alpha[k]=cut==StopRate?129:1+(h*h*2)/(256+shunt*shunt/260);
        int dx=(bound(q+c.s[k]*g[39]/1024,2048)-c.s[k])*c.alpha[k]+c.carry[k];
        next[k]=c.s[k]+dx/RADIX;c.carry[k]=dx%RADIX;
        act+=ab(next[k]);c.ac[k]=bound(ac[k],624);
    }
    c.dend=bound(act/4-c.activity,2048);c.activity=act/4;
}
HD void probe_contract(const Flags& opt,Cell& c,const int8_t* g,int cut,int* sum,const Wiring* wire){
    int r[4],x[4],a[4]={},vel[4]={},power=0;
    for(int i=0;i<4;i++){r[i]=c.ac[i];x[i]=c.s[i];}
    for(auto w:c.out.weight)power+=w*w;
    int scale=power/1024;
    int rate=(270+g[9]/2)*1900/(1900+sq(lo(scale,1000)));
    probe_contacts(opt,c.out,x,r,c.recent,a,vel,g,c.net*(128+g[16]),rate,cut);
    for(int k=0;k<4;k++)c.mus[k]=bound(a[k]*(96+g[77]/2)/4,26000);
    int den=1;
    for(int k=0;k<4;k++)den+=sq(c.mus[k]/4);
    int norm0=hi(1,root(den)*4);
    for(int k=0;k<4;k++){
        int j=wire?wire->out[k]:k,v=c.mus[k];
        sum[j]+=v;
        c.pre[k]+=(v*260/norm0-c.pre[k])/6;
        c.recent[k]+=(c.pre[k]-c.recent[k])/9;
    }
}
HD Motor probe_tick(const Flags& opt,Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill,const Wiring* wire=nullptr){
    auto g=dna.x;
    int n=p.n,echo=0;
    int level=lo(2800,root(pos(stock-BIRTH)*5))-lo(1024,pos(BIRTH-stock)/32);
    int sum[M]={},avg[M]={},rates[M]={};
    I next[M];
    for(int k=0;k<MUS;k++)echo+=p.copy.lane[k];
    echo/=MUS;
    int cost=upkeep(p);bill=cost/2048;p.frac=cost%2048;
    // Serial membrane relaxation. New branches conduct into older
    // neighbours in the same interval; feedback traverses one delay.
    for(int i=n-1;i>=0;i--){
        Cell& self=p.z[i];
        int slew=32+3*(128+int(g[11]));
        self.net=bound(de+self.synthesis-self.flow_ema/32,2048);
        self.flow_ema+=bound(self.net,slew);
        probe_integrate(opt,p.z[i],g,p,f,self.net,cut,next,echo,level,wire);
        for(int k=0;k<M;k++)p.z[i].s[k]=next[k];
        if(cut==Synchronize&&n>1)for(int k=0;k<M;k++){avg[k]+=next[k];rates[k]+=p.z[i].alpha[k];}
    }
    for(int i=0;i<n;i++){
        Cell& c=p.z[i];
        for(int k=0;k<M;k++){
            c.s[k]=cut==Synchronize&&n>1?avg[k]/n:c.s[k];
            if(cut==Synchronize&&n>1)c.alpha[k]=rates[k]/n;
        }
        if(c.no){
            probe_contract(opt,c,g,cut,sum,wire);
        }
    }
    Motor u{};
    for(int k=0;k<M;k++){
        sum[k]=sum[k]/hi(1,p.muscular);
    }
    int v[M],s2=0;
    for(int k=0;k<M;k++){
        int q=p.z[0].quad[k],j=wire?wire->out[q]:q,h=wire?wire->out[(q+2)%4]:(q+2)%4;
        v[j]=bound(sum[j]-sum[h],16000);s2+=sq(pos(v[j]));
    }
    const int lim=lo(416,264+g[6]);
    const int scale0=hi(lim,root(s2+sq(96)));
    for(int k=0;k<M;k++)u.lane[k]=pos(v[k])*lim/scale0;
    p.copy=u;
    // An efferent copy excludes synthesis from the external teaching flux.
    int oldbill=bill;
    if(!opt.freeze_topology)develop(p,g,cap,stock,level,bill);
    for(int i=0;i<p.n;i++)p.z[i].synthesis=opt.freeze_topology?0:bill-oldbill;
    if(cut==Synchronize)synchronize(p);
    return u;
}
HD void probe_uptake(const Flags& opt,Lagoon& s){
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i];if(!a.e)continue;
        int j=boxof(s,a.p),count=0;
        if(a.contacts)continue;
        for(int l=i;l<s.n;l++)count+=s.a[l].e&&boxof(s,s.a[l].p)==j;
        Basin& b=s.b[j];int total=0,gain=0,cost=0,mass=0;
        for(int k=0;k<s.species;k++)total+=b.c[k];
        for(int k=0;k<s.species;k++){
            int take=lo(b.m[k]/count,s.umax*b.c[k]/(s.km+total));
            b.m[k]-=take*count;s.extracted[k]+=take*count;mass+=take;
            gain+=take*pos(s.eps[k]);cost+=take*pos(-s.eps[k]);
            b.c[k]=density(b.m[k],b.water);
        }
        if(opt.neutral_enthalpy)gain=cost=0;
        for(int l=i;l<s.n;l++)if(s.a[l].e&&boxof(s,s.a[l].p)==j){
            Animal& z=s.a[l];z.e=pos(z.e+gain-cost);z.income+=gain;z.loss+=cost;z.absorbed+=mass;
        }
        for(int l=i+1;l<s.n;l++)if(boxof(s,s.a[l].p)==j)s.a[l].contacts=1;
    }
}
HD void probe_advance(const Flags& opt,Lagoon& s,const V* u,const int* rent){
    tide_step(s);int before[4];
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i];before[i]=a.e;if(!a.e)continue;
        a.aliveTicks++;int j=boxof(s,a.p);
        V w=velocity(s.b[j]),drift=w+scale(a.v-w,256-a.drag,256);
        V v=limit(drift+scale(u[i],1,a.mass),114);
        int mx=pos(norm2(v-w)-norm2(drift-w))*a.mass/15500+norm2(v-drift)/110;
        a.rent+=rent[i];a.motor+=mx;spend(a,BASE+mx+rent[i]);
        if(!a.e)continue;
        a.force={};a.v=v;a.p=a.p+v;confine(s,a,j);
    }
    for(int i=0;i<s.n;i++)for(int l=0;l<i;l++){
        Animal &a=s.a[i],&b=s.a[l];if(!a.e||!b.e)continue;
        V d=a.p-b.p;int rr=norm2(d);if(rr>=sq(2*RAD))continue;
        int ia=boxof(s,a.p),ib=boxof(s,b.p),r=hi(1,root(rr));V n=rr?scale(d,1024,r):V{};
        int z=pos(-dot(a.v-b.v,n)/1024)*5*a.mass*b.mass/(4*(a.mass+b.mass));
        V kick=scale(n,RAD-r/2+1,1024);
        a.p=a.p+kick;b.p=b.p-kick;
        a.v=a.v+scale(n,z/a.mass,1024);b.v=b.v-scale(n,z/b.mass,1024);
        a.force=a.force+scale(n,z/a.mass,1024);b.force=b.force-scale(n,z/b.mass,1024);
        impact(a,z/a.mass);impact(b,z/b.mass);confine(s,a,ia);confine(s,b,ib);
    }
    for(int i=0;i<s.n;i++)s.a[i].contacts=0;
    probe_uptake(opt,s);
    ledger13(s,false);
    for(int i=0;i<s.n;i++)s.a[i].flow=s.a[i].e-before[i];
}
}
