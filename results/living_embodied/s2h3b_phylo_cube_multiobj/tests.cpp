#include "brain.hpp"
#include <cstring>
using namespace infant;
template<class R> void equal(const Brain &u,const R &v,bool ref=false){
#define EQ(z) assert(!std::memcmp(&u.z,&v.z,sizeof(u.z)))
  EQ(Vt);EQ(res_work);EQ(trunk_work);EQ(n);EQ(first_step);EQ(imu);EQ(self);EQ(rel);EQ(col);EQ(remodel);EQ(dither);
  EQ(self_rms);EQ(other_rms);EQ(atp);EQ(atp_active);EQ(Vprev);EQ(delta);EQ(E);EQ(mod);
  EQ(last);EQ(f_slow);EQ(baseline);EQ(smooth);EQ(drive);
#define ARR(z) assert(!std::memcmp(&u.z,&v.z,sizeof(v.z)))
  ARR(center);ARR(beta);ARR(value);ARR(mu);ARR(h);ARR(feat);
  if constexpr(std::is_same_v<R,Brain>){EQ(cap);EQ(active);EQ(cooldown);EQ(nov);EQ(remodel_total);}
  for(int i=0;i<u.n;i++){
    EQ(a[i].force);EQ(a[i].load);EQ(a[i].velocity);EQ(a[i].dq);EQ(a[i].out_ema);ARR(a[i].syn);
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
  double cost=b.res_work/b.n;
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
extern "C" void trace(int n,int arm,int audit,const float *dna,const double *x,double *out,int cap){
 Brain b(n,dna,arm,cap),hi=b,lo=b;
 for(int t=0;t<500;t++,x+=134,out+=32){
    Z z{x[131],x[132],x[133]};
    b.tick(x,x+107,out,true,true,z,0.);
    out[24]=b.active; out[25]=b.E;
    for(int j=0;j<3;j++){out[26+j]=b.rel[j];out[29+j]=b.last[j];}
    if(audit){
      double y[24];
      for(auto*p:{&hi,&lo}){
        p->tick(x,x+107,y,true,true,z,p==&hi?1000.:-1000.);
        assert(!memcmp(y,out,n*sizeof(double))); equal(*p,b);
      }
      for(int i=0;i<n;i++)assert(b.a[i].load==0||b.g.tactile);
      for(int j=0;j<8;j++)assert(b.feat[2*(cap+b.g.trunk)+j]==b.last[3+j]);
    }
 }
}
