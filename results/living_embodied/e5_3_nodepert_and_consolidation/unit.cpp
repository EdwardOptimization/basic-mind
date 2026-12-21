#include "stage.cpp"
#undef MOTOR_COUNT
namespace Ref {
using namespace std;
#define MOTOR_COUNT 8
#include "../e3_scale500k_multimorph/core.hpp"
#undef MOTOR_COUNT
}
#include <random>
extern "C" void invariants(const double *g,int mode,int trials,double *err){
  using namespace Quad;
  Brain b(g,mode);
  mt19937 gen(953);
  uniform_real_distribution<F> rnd(-1.5,1.5);
  double odd=0,zero=0;
  for(int j=0;j<trials;j++){
    Cell a{rnd(gen),rnd(gen),rnd(gen)}, n{-a.w,-a.s,-a.t}, z{};
    F w=rnd(gen),nw=-w,zw=0,u=rnd(gen),m=abs(rnd(gen))*4;
    F sat=bound(rnd(gen)),cap=b.cons && j%2? 2*b.g[52]*sat:0;
    F el=b.cons?.02f*b.g[52]*b.g[56]*(1-sat):0;
    auto d=delta(a,u,m,b.g),e=delta(n,-u,m,b.g);
    plastic(a,w,u,m,b.g,cap,el);plastic(n,nw,-u,m,b.g,cap,el);
    plastic(z,zw,0,m,b.g,cap,el);
    for(auto v:{a.w+n.w,a.s+n.s,a.t+n.t,w+nw,d.w+e.w,d.s+e.s,d.t+e.t}){
      assert(isfinite(v));odd=max(odd,double(abs(v)));
    }
    for(auto v:{z.w,z.s,z.t,zw}){
      assert(isfinite(v));zero=max(zero,double(abs(v)));
    }
  }
  err[0]=odd;err[1]=zero;
}
// Same driver, raw inputs, OU and consequences. Old code separately instantiated.
extern "C" int reduction(const double *g,int mode,int steps){
 using namespace Quad;
 Brain a(g,mode),b(g,mode+2),orig(g,0);
 assert(!b.cons);
 Ref::Brain ref(g);
 Ref::Net old;
 static_assert(sizeof old==sizeof net);
 memcpy(&old,&net,sizeof net);
 mt19937 gen(953);
 uniform_real_distribution<F> val(-1,1);
 int active=0;
 for(int t=0;t<steps;t++){
  F x[D],noise[N*J],u[N],v[N],p[N],q[N],r[N],s[N],y[N],z[N];
  for(auto &f:x)f=val(gen);
  x[3*N]=.95f;
  for(auto &f:noise)f=val(gen);
  F reward=val(gen);
  if(t%100<50) for(int index:{0,1})a.sense.ex[index]=b.sense.ex[index]=orig.sense.ex[index]=ref.sense.ex[index]=25.f;
  a.action(net,x,noise,false,u,v);b.action(net,x,noise,false,p,q);
  orig.action(net,x,noise,false,r,s);ref.action(old,x,noise,false,y,z);
  a.update(reward,true);b.update(reward,true);
  orig.update(reward,true);ref.update(reward,true);
  assert(!memcmp(u,p,sizeof u)&&!memcmp(r,y,sizeof r));
#define SAME(i,j,obj) assert(!memcmp(&i.obj,&j.obj,sizeof i.obj))
#define COMPARE(i,j) SAME(i,j,cell);SAME(i,j,ou);SAME(i,j,elig);SAME(i,j,mean);SAME(i,j,gate);SAME(i,j,latent);SAME(i,j,sense.err)
  COMPARE(a,b);COMPARE(orig,ref);SAME(a,b,anchor);
  if(a.gate>0)active++;
  if(a.np)for(auto &row:a.ou) for(int j=1;j<J;j++)assert(row[j]==0);
 }
 return active;
}
