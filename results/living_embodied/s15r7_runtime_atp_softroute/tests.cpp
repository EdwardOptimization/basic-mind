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
      if(a>=2){
        double sum=0;
        for(auto v:rank)sum+=std::exp(rank[0].first-v.first);
        for(auto v:rank)if(k==v.second)assert(p>0 && std::abs(p-std::exp(rank[0].first-v.first)/sum)<1e-12);
      }else assert((p>0)==(k==rank[0].second || (b.active>1 && k==rank[1].second)));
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
    assert(winners==(a<2?2:8) && std::abs(ps-1)<1e-12);
    if(a<2)assert(ss>=.5-1e-6 && mx>=.5);
  }
}
extern "C" void tiecheck(int arm,const float *dna){
  Brain b(6,dna,arm);
  double x[50]{}, eps[6]{}, o[6]{};
  for(int k=0;k<8;k++){b.center[k]={}; b.beta[k]=1;}
  b.tick(x,eps,o,true,true,{},0);
  if(arm>=2){ for(double p:b.mu)assert(p==.125);return; }
  assert(b.mu[0]==.5 && b.mu[1]==.5);
  for(int k=2;k<8;k++) assert(!b.mu[k]);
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
