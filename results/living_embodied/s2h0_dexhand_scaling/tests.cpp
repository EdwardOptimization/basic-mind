#include "brain.hpp"
#include <cstring>
#include <random>
using namespace infant;
// Exact equality of all persistent and scratch variables. Compare channel contents, not vector pointers.
template<class R> void equal(const Brain &u,const R &v,bool ref=false){
#define EQ(z) assert(!std::memcmp(&u.z,&v.z,sizeof(u.z)))
  EQ(n);EQ(first_step);EQ(imu);EQ(self);EQ(rel);EQ(col);EQ(remodel);EQ(dither);
  EQ(self_rms);EQ(other_rms);EQ(atp);EQ(atp_active);EQ(Vprev);EQ(delta);EQ(E);EQ(mod);
  EQ(last);EQ(baseline);EQ(smooth);EQ(drive);
#define ARR(z) assert(!std::memcmp(&u.z,&v.z,sizeof(v.z)))
  ARR(center);ARR(beta);ARR(value);ARR(mu);ARR(h);ARR(feat);
  if constexpr(std::is_same_v<R,Brain>){EQ(cap);EQ(active);EQ(cooldown);EQ(nov);EQ(remodel_total);}
  for(int i=0;i<u.n;i++){
    EQ(a[i].velocity);EQ(a[i].dq);EQ(a[i].out_ema);ARR(a[i].syn);
    EQ(a[i].q);EQ(a[i].prev);EQ(a[i].power);EQ(a[i].cross);EQ(a[i].r);EQ(a[i].color);
  }
#undef ARR
#undef EQ
}
extern "C" double silent(int arm,const float*dna,int cap){
  Brain b(6,dna,arm,cap); b.active=b.cap;
  double x[50]{}, eps[6]{}, o[6]{};
  for(int k=0;k<b.cap;k++){
    b.center[k]={};b.beta[k]=b.g.initial;
    for(auto &c:b.a)for(int j=2*k;j<2*k+2;j++) c.syn[j]={.65,-.4,.3,.2,-.7};
  }
  // Identical active populations, then an exactly silent, previously consolidated column.
  b.tick(x,eps,o,true,true,{},0);
  double cost=b.remodel_total;
  b.center[0][0]=1.e100;b.beta[0]=4.;
  for(int t=0;t<64;t++){
    auto old=b;
    b.tick(x,eps,o,true,true,{},0);
    assert(b.mu[0]==0.);
    for(int i=0;i<6;i++)for(int j=0;j<2;j++){
      auto &s=b.a[i].syn[j], &q=old.a[i].syn[j];
      assert(q.w!=0 && q.s1!=0 && q.s2!=0 && s.w==q.w && s.s1==q.s1 && s.s2==q.s2);
    }
  }
  return cost;
}

extern "C" void algebra(int arm,const float *dna){
  Gene g(dna,arm);
  std::mt19937 rng(30+arm);
  std::normal_distribution<double> R;
  for(int t=0;t<100000;t++){
    double w=R(rng),x=R(rng),y=R(rng),z=R(rng),c=R(rng),p=t%2?1:g.bal;
    auto a=g.change(w,x,y,z,c,p),b=g.change(-w,-x,-y,-z,c,p),d=g.change(0,0,0,0,c,p);
    for(int j=0;j<3;j++)assert(a[j]==-b[j] && d[j]==0);
  }
}
// Data layout: [0,86) senses, [86,110) noise, [110,116) six-dimensional target.
extern "C" void trace(int arm,int n,int T,int cap,const float *dna,const double *x,double *out,int audit){
  Brain b(n,dna,arm,cap),pos=b,neg=b;
  assert(b.active==(arm<2?8:0));
  for(auto &c:b.a)for(auto &s:c.syn)assert(!s.w&&!s.s1&&!s.s2&&!s.e&&!s.lag);
  for(int t=0;t<T;t++,x+=116,out+=38){
    Z z{};std::copy_n(x+110,6,z.begin());
    b.tick(x,x+86,out,true,true,z,0);
    for(int j=0;j<6;j++){
      out[24+j]=b.rel[j]/.2;
      out[30+j]=b.last[j]/.45;
    }
    out[36]=b.E;out[37]=b.active;
    if(audit){
      double actions[24];
      for(auto u:{&pos,&neg}){
        u->tick(x,x+86,actions,true,true,z,u==&pos?1000:-1000);
        assert(!memcmp(out,actions,n*sizeof(double)));
        equal(b,*u);
      }
      for(int k=b.active;k<b.cap;k++)for(auto &c:b.a)for(int j=2*k;j<2*k+2;j++){
        auto &s=c.syn[j];assert(!s.w&&!s.s1&&!s.s2&&!s.e&&!s.lag);
      }
    }
  }
}
