#include "brain.hpp"
#include <cassert>
#include <cstring>
#include <random>
using namespace infant;
extern "C" void checkmath(int a, const float *dna) {
  Gene g(dna, a);
  std::mt19937 rng(817 + a);
  std::normal_distribution<double> R;

  Brain ua(6,dna,a),ub=ua;
  for (int t = 0; t < 100000; t++) {
    if(t%256==0){ua=Brain(6,dna,a);ub=ua;}
    double X[50],eps[6],U[6],B[6];for(double &e:X)e=R(rng)*.2;for(double &e:eps)e=R(rng);
    Z target{R(rng),R(rng),R(rng)};
    ua.tick(X,eps,U,true,true,target,0.);X[18]*=-1;ub.tick(X,eps,B,true,true,target,0.);
    assert(!memcmp(U,B,sizeof U));for(int j=0;j<6;j++)assert(!memcmp(&ua.a[j],&ub.a[j],sizeof(Channel)));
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
template<class R> void equal(const Brain &u,const R &v,bool ref=false){
#define EQ(z) assert(!std::memcmp(&u.z,&v.z,sizeof(u.z)))
  EQ(n); EQ(first_step); EQ(imu); EQ(self); EQ(rel); EQ(col); EQ(remodel); EQ(dither); if constexpr (std::is_same_v<R,Brain>){EQ(self_rms);EQ(other_rms);EQ(atp);EQ(atp_active);} EQ(value);
  EQ(Vprev);  EQ(delta); EQ(E); EQ(mod);
  EQ(last); EQ(center); EQ(beta); EQ(baseline); EQ(smooth); EQ(mu); EQ(h); EQ(feat); EQ(drive);
  assert(u.a.size()==v.a.size());
  for(int i=0;i<u.n;i++)EQ(a[i]);
#undef EQ
}
extern "C" void tracebrain(int a, int n, int T, const float *dna,
                           const double *data, double *out,const int *labels,int sparse) {
  Brain b(n,dna,a),plus=b,minus=b,yflip=b;

  for(auto &c:b.a)for(auto &s:c.syn)assert(!s.w&&!s.s1&&!s.s2&&!s.e&&!s.lag);
  for(int k=0;k<8;k++)assert(!b.h[k][0]&&!b.h[k][1]&&!b.value[k]);
  for (int t = 0; t < T; t++, data += 68, out += 52) {
    Z z{data[62], data[63], data[64]};
    auto before=b;
    bool obs=!sparse || t%10==0;
    out[12]=b.tick(data,data+50,out,data[66],data[67],z,data[65],obs,labels);
    out[13]=8; out[14]=b.Vprev; out[15]=b.atp;
    double col=0,work=0,rem=0;
    for(int j=0;j<n;j++){
      work+=out[j]*out[j];
      for(int i=0;i<25;i++)rem+=std::abs(b.a[j].syn[i].w-before.a[j].syn[i].w);
    }
    for(int k=0;k<8;k++)col+=sqrt(b.mu[k]*(b.h[k][0]*b.h[k][0]+b.h[k][1]*b.h[k][1])+1e-8);
    assert(std::abs(col/8+1.6*rem/n+12*out[12]+.6*work/n-b.atp_active)<1e-12);
    out[24]=b.atp_active;out[25]=b.col;out[26]=b.remodel;out[27]=b.dither;
    out[28]=b.delta;out[29]=b.baseline;out[30]=b.smooth;out[31]=b.E;
    if(!obs){
      assert(b.E==0 && b.baseline==before.baseline && b.smooth==before.smooth);
      assert(std::abs(b.delta-b.g.gamma*(b.Vprev-before.Vprev))<1e-15);
    }
    double flipped[50], o[12]{};
    std::copy_n(data,50,flipped);
    flipped[3*n]*=-1;
    auto check=[&](Brain &test,const double *x,double v){
      assert(test.tick(x,data+50,o,data[66],data[67],z,v,obs,labels)==out[12]);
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
        assert(!b.g.hebb && b.g.fixed);
      }
    }
    for(double v:b.beta)assert(v==.18+3.9*gate(b.g.b[46]));
    if(!data[66]){
      assert(!memcmp(b.self_rms,before.self_rms,sizeof(b.self_rms)));
      assert(!memcmp(b.other_rms,before.other_rms,sizeof(b.other_rms)));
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

#define infant r8
#include "reference.hpp"
#undef infant
extern "C" void reference(int a,int n,int T,const float *dna,const double *d){
  r8::Brain m(n,dna,2);
  Brain b(n,dna,a);
  assert(!memcmp(b.g.b,m.g.b,sizeof(b.g.b)));
  assert(!memcmp(b.g.W,m.g.W,sizeof(b.g.W)));
  for(int t=0;t<T;t++,d+=68){
    Z z{d[62],d[63],d[64]};
    double o[12],r[12];
    double v=b.tick(d,d+50,o,d[66],d[67],z,d[65]);
    assert(v==m.tick(d,d+50,r,d[66],d[67],z,d[65]));
    equal(b,m,true);
    assert(!memcmp(o,r,n*sizeof(double)));
  }
}
