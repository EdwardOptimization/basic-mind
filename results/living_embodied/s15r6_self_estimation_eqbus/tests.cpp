#include "brain.hpp"
#define infant r5ref
#include "../s15r5b_top2_microcolumn/brain.hpp"
#undef infant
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
  EQ(n); EQ(first_step); EQ(imu); EQ(self); EQ(rel); EQ(hat); EQ(value);
  EQ(Vprev); EQ(err_base); EQ(err_pred); EQ(delta); EQ(E); EQ(mod);
  EQ(last); EQ(center); EQ(beta); EQ(baseline); EQ(smooth); EQ(mu); EQ(h); EQ(feat); EQ(drive);
  assert(u.a.size()==v.a.size());
  for(int i=0;i<u.n;i++)EQ(a[i]);
#undef EQ
}
extern "C" void tracebrain(int a, int n, int T, const float *dna,
                           const double *data, double *out,const int *labels) {
  Brain b(n,dna,a),plus=b,minus=b,yflip=b;
  r5ref::Brain base(n,dna,2);
  for(auto &c:b.a)for(auto &s:c.syn)assert(!s.w&&!s.s1&&!s.s2&&!s.e&&!s.lag);
  for(int k=0;k<8;k++)assert(!b.h[k][0]&&!b.h[k][1]&&!b.value[k]&&b.hat[k]==Z{});
  for (int t = 0; t < T; t++, data += 68, out += 52) {
    Z z{data[62], data[63], data[64]};
    auto before=b;
    out[12]=b.tick(data,data+50,out,data[66],data[67],z,data[65],true,labels);
    out[13]=8; out[14]=b.Vprev; out[15]=b.err_pred;
    double flipped[50], o[12]{};
    std::copy_n(data,50,flipped);
    flipped[3*n]*=-1;
    auto check=[&](Brain &test,const double *x,double v){
      assert(test.tick(x,data+50,o,data[66],data[67],z,v,true,labels)==out[12]);
      for(int i=0;i<n;i++)assert(o[i]==out[i]);
      equal(test,b);
    };
    check(yflip,flipped,data[65]);
    if(b.g.est){
      check(plus,data,data[65]+1000);
      check(minus,data,data[65]-1000);
    }
    if(a==0){
      assert(base.tick(data,data+50,o,data[66],data[67],z,data[65])==out[12]);
      for(int i=0;i<n;i++){
        assert(o[i]==out[i]);
        assert(!memcmp(base.a[i].syn,b.a[i].syn,21*sizeof(Syn)));
      }
      assert(!memcmp(b.h,base.h,sizeof(b.h))&&!memcmp(b.mu,base.mu,sizeof(b.mu)));
    }
    if(!data[66]){
      assert(!memcmp(b.imu,before.imu,sizeof(b.imu))&&!memcmp(b.self,before.self,sizeof(b.self)));
      assert(b.err_base==before.err_base&&b.baseline==before.baseline&&b.smooth==before.smooth);
      for(int i=0;i<n;i++)assert(!memcmp(&b.a[i].velocity,&before.a[i].velocity,sizeof(Sensor)));
      assert(!memcmp(b.center,before.center,sizeof(b.center))&&!memcmp(b.beta,before.beta,sizeof(b.beta)));
    }
    if(!data[67]) for(int j=0;j<n;j++)
      assert(!memcmp(b.a[j].syn,before.a[j].syn,sizeof(b.a[j].syn)));
    for(int k=0;k<8;k++)if(!data[67]||!b.mu[k])
      assert(b.value[k]==before.value[k]&&b.hat[k]==before.hat[k]);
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
      assert((p>0)==(k==rank[0].second || (b.active>1 && k==rank[1].second)));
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
    assert(winners==std::min(2,b.active) && std::abs(ps-1)<1e-12);
    assert(ss>=.5-1e-6 && mx>=.5);
  }
}
extern "C" void tiecheck(int arm,const float *dna){
  Brain b(6,dna,arm);
  double x[50]{}, eps[6]{}, o[6]{};
  for(int k=0;k<8;k++){b.center[k]={}; b.beta[k]=1;}
  b.tick(x,eps,o,true,true,{},0);
  assert(b.mu[0]==.5 && b.mu[1]==.5);
  for(int k=2;k<8;k++) assert(!b.mu[k]);
}


// Full sensor path, independent of motor learning. Include the initial tick.
extern "C" void features(int a,int n,int T,const float *dna,const double *x,double *o){
  Brain b(n,dna,a);
  double eps[12]{}, act[12]{};
  for(int t=0;t<T;t++,x+=68,o+=27){
    b.tick(x,eps,act,true,false,{x[62],x[63],x[64]},0.);
    if(b.g.eq){
      for(int j=0;j<8;j++)o[j]=b.last[3+j];
      for(int j=0;j<n;j++)o[8+j]=b.a[j].dq;
    }
    if(b.g.est){
      for(int j=0;j<3;j++){o[20+j]=b.rel[j];o[23+j]=b.last[j];}
      o[26]=b.E;
    }
  }
}
