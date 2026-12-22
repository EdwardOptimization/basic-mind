#include "brain.hpp"
#include <cassert>
#include <cstring>
#include <random>
using namespace infant;
extern "C" void checkmath(int a, const float *dna) {
  Gene g(dna, a);
  std::mt19937 rng(817 + a);
  std::normal_distribution<double> R;

  for (int t = 0; t < 100000; t++) {
    double x = R(rng), y = R(rng), z = R(rng), u = R(rng), c = R(rng),
           tau = t & 1 ? 1 : g.bal;
    auto p = g.change(x, y, z, u, c, tau), m = g.change(-x, -y, -z, -u, c, tau),
         d = g.change(0, 0, 0, 0, c, tau);
    for (int j = 0; j < 3; j++)
      assert(p[j] == -m[j] && d[j] == 0);

    assert(soft(x) == -soft(-x));
    if(a&1){
      Channel c;
      c.out_ema=y;
      auto d=c;
      assert(c.eligibility(x,u,true,g)==x-y);
      assert(d.eligibility(x,u+1000,true,g)==x-y && c.out_ema==d.out_ema);
    }
  }
}
// Exact equality of all persistent and scratch variables. Compare channel contents, not vector pointers.
void equal(const Brain &u,const Brain &v){
#define EQ(z) assert(!std::memcmp(&u.z,&v.z,sizeof(u.z)))
  EQ(n); EQ(first_step); EQ(imu); EQ(self); EQ(rel); EQ(col); EQ(remodel); EQ(dither); EQ(atp); EQ(value);
  EQ(Vprev);  EQ(delta); EQ(E); EQ(mod);
  EQ(last); EQ(center); EQ(beta); EQ(baseline); EQ(smooth); EQ(mu); EQ(h); EQ(feat); EQ(drive);
  assert(u.a.size()==v.a.size());
  for(int i=0;i<u.n;i++)EQ(a[i]);
#undef EQ
}
extern "C" void tracebrain(int a, int n, int T, const float *dna,
                           const double *data, double *out,const int *labels) {
  Brain b(n,dna,a),plus=b,minus=b,yflip=b;

  for(auto &c:b.a)for(auto &s:c.syn)assert(!s.w&&!s.s1&&!s.s2&&!s.e&&!s.lag);
  for(int k=0;k<8;k++)assert(!b.h[k][0]&&!b.h[k][1]&&!b.value[k]);
  for (int t = 0; t < T; t++, data += 68, out += 52) {
    Z z{data[62], data[63], data[64]};
    auto before=b;
    out[12]=b.tick(data,data+50,out,data[66],data[67],z,data[65],labels);
    out[13]=8; out[14]=b.Vprev; out[15]=b.atp;
    double col=0,work=0,rem=0;
    for(int j=0;j<n;j++){
      work+=out[j]*out[j];
      for(int i=0;i<25;i++)rem+=std::abs(b.a[j].syn[i].w-before.a[j].syn[i].w);
    }
    for(int k=0;k<8;k++)col+=sqrt(b.mu[k]*(b.h[k][0]*b.h[k][0]+b.h[k][1]*b.h[k][1])+1e-8);
    assert(std::abs(col/8+6*rem/n+4*out[12]+.2*work/n-b.atp)<1e-12);
    double flipped[50], o[12]{};
    std::copy_n(data,50,flipped);
    flipped[3*n]*=-1;
    auto check=[&](Brain &test,const double *x,double v){
      assert(test.tick(x,data+50,o,data[66],data[67],z,v,labels)==out[12]);
      for(int i=0;i<n;i++)assert(o[i]==out[i]);
      equal(test,b);
    };
    check(yflip,flipped,data[65]);
    {
      check(plus,data,data[65]+1000);
      check(minus,data,data[65]-1000);
    }
    for(int i=0;i<n;i++){
      auto &c=b.a[i];
      double old=before.a[i].out_ema, post=out[i]-old;
      assert(c.out_ema==(data[66]? old+b.g.rate*post : old));
      if(data[67])for(int j=0;j<25;j++){
        auto &r=before.a[i].syn[j];
        assert(c.syn[j].e==b.g.trace*r.e+r.lag);
        if(a&1)assert(c.syn[j].lag==(j==24?c.dq:b.feat[j])*post);
      }
    }
    if(a>=2)for(double v:b.beta)assert(v==.18+3.9*gate(b.g.b[46]));
    if(!data[66]){
      assert(!memcmp(b.imu,before.imu,sizeof(b.imu))&&!memcmp(b.self,before.self,sizeof(b.self)));
      assert(b.baseline==before.baseline&&b.smooth==before.smooth);
      for(int i=0;i<n;i++)assert(!memcmp(&b.a[i].velocity,&before.a[i].velocity,sizeof(Sensor)));
      assert(!memcmp(b.center,before.center,sizeof(b.center))&&!memcmp(b.beta,before.beta,sizeof(b.beta)));
    }
    if(!data[67]) for(int j=0;j<n;j++)
      assert(!memcmp(b.a[j].syn,before.a[j].syn,sizeof(b.a[j].syn)));
    for(int k=0;k<8;k++)if(!data[67]||!b.mu[k])
      assert(b.value[k]==before.value[k]);
    // Independent ranking from pre-update state.
    std::vector<std::pair<double,int>> rank;
    for(int k=0;k<b.active;k++) {
      double dist=0;
      if(k<before.active) for(int j=0;j<11;j++){
        double delta=b.last[j]-before.center[k][j];
        dist+=delta*delta;
      }
      rank.emplace_back(before.beta[k]*dist,k);
    }
    std::sort(rank.begin(),rank.end());
    int winners=0;
    double ps=0, ss=0, mx=0;
    for(int k=0;k<b.active;k++){
      double p=out[16+k]=b.mu[k];
      {
        double sum=0;
        for(auto v:rank)sum+=std::exp(rank[0].first-v.first);
        for(auto v:rank)if(k==v.second)assert(p>0 && std::abs(p-std::exp(rank[0].first-v.first)/sum)<1e-12);
      }
      winners+=p>0; ss+=p*p; ps+=p; mx=std::max(mx,p);
      if(!p) {
        assert(b.center[k]==before.center[k] && b.beta[k]==before.beta[k]);
        assert(!b.feat[2*k] && !b.feat[2*k+1]);
      }
      for(int j=2*k;j<2*k+2;j++) for(int i=0;i<n;i++){
        auto &s=b.a[i].syn[j]; auto &r=before.a[i].syn[j];
        if(!p) assert(s.w==r.w && s.s1==r.s1 && s.s2==r.s2);
        if(data[67]){
          assert(s.e==b.g.trace*r.e+r.lag);
          if(!p) assert(s.lag==0);
        }
      }
    }
    assert(winners==8 && std::abs(ps-1)<1e-12);

  }
}
extern "C" void tiecheck(int arm,const float *dna){
  Brain b(6,dna,arm);
  double x[50]{}, eps[6]{}, o[6]{};
  for(int k=0;k<8;k++){b.center[k]={}; b.beta[k]=1;}
  b.tick(x,eps,o,true,true,{},0);
  for(double p:b.mu)assert(p==.125);
}


// Full sensor path, independent of motor learning. Include the initial tick.
extern "C" void features(int a,int n,int T,const float *dna,const double *x,double *o){
  Brain b(n,dna,a);
  double eps[12]{}, act[12]{};
  for(int t=0;t<T;t++,x+=68,o+=27){
    b.tick(x,eps,act,true,false,{x[62],x[63],x[64]},0.);
    {
      for(int j=0;j<8;j++)o[j]=b.last[3+j];
      for(int j=0;j<n;j++)o[8+j]=b.a[j].dq;
    }
    {
      for(int j=0;j<3;j++){o[20+j]=b.rel[j];o[23+j]=b.last[j];}
      o[26]=b.E;
    }
  }
}

#include "reference.hpp"
#include "reference_fixed.hpp"
// Independent implementation retains R7's original interleaved update, then
// substitutes the next lag *after* the tick. Current output cannot use it.
template<class Model>
void compare_model(int arm,int n,int T,const float *dna,const double *d,double *err){
  Model m(n,dna,2);
  r7::Brain raw(n,dna,2),rawzero(n,dna,2);
  Brain b(n,dna,arm), zero(n,dna,arm);
  double avg[12]{},x[50]{},eps[12]{};
  float alt[72];
  std::copy_n(dna,72,alt);
  for(int j:{33,51,53,55})alt[j]+=4;
  if(arm>=2)for(int j:{48,49,50})alt[j]-=3;
  Brain neutral(n,alt,arm);
  for(int t=0;t<T;t++,d+=68){
    Z z{d[62],d[63],d[64]};
    double o[12],r[12],q[12],oz[12],rz[12],u[12];
    bool adapt=d[66], learn=d[67];
    b.tick(d,d+50,o,adapt,learn,z,d[65]);
    neutral.tick(d,d+50,u,adapt,learn,z,d[65]);
    equal(b,neutral);
    m.tick(d,d+50,r,adapt,learn,z,d[65]);
    raw.tick(d,d+50,q,adapt,learn,z,d[65]);
    zero.tick(x,eps,oz,true,true,{},0.);
    rawzero.tick(x,eps,rz,true,true,{},0.);
    for(int i=0;i<n;i++){
      if(arm&1){
        double v=r[i]-avg[i];
        if(learn)for(int j=0;j<25;j++)m.a[i].syn[j].lag=v*(j==24?m.a[i].dq:m.feat[j]);
        if(adapt)avg[i]+=m.g.rate*v;
      }
      assert(!memcmp(m.a[i].syn,b.a[i].syn,sizeof(b.a[i].syn)));
      assert(o[i]==u[i] && oz[i]==0 && rz[i]==0);
      err[0]=std::max(err[0],std::abs(o[i]-r[i]));
      err[1]=std::max(err[1],std::abs(o[i]-q[i]));
      err[2]=std::max(err[2],std::abs(oz[i]-rz[i]));
    }
  }
  assert(!err[0] && !err[2] && (arm||!err[1]));
}
extern "C" void reference(int a,int n,int T,const float *dna,const double *d,double *err){
  if(a>=2)compare_model<r7fixed::Brain>(a,n,T,dna,d,err);
  else compare_model<r7::Brain>(a,n,T,dna,d,err);
}
