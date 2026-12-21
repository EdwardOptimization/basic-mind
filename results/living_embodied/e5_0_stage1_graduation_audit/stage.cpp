#if MOTOR_COUNT == 8
#define MODEL_PATH "../e3_scale500k_multimorph/raw/quad.xml"
#define NET_PATH "../e3_scale500k_multimorph/raw/net.bin"
#else
#define MODEL_PATH "../e3_scale500k_multimorph/raw/crawler.xml"
#define NET_PATH "../e3_scale500k_multimorph/raw/crawler.bin"
#endif
#include "world.hpp"
#include <cassert>
#include <sstream>
#include <iomanip>
#include <string>
using namespace std;
static_assert(sizeof(mjtNum)==8 && sizeof(F)==4 && P==52);
enum Test {ABA,Front,Rear,Gain,Crawler};
const char* names[]={"aba","front","rear","gain","crawler"};
const char* arms[]={"E3","E1c","Explore-Frozen","Frozen-Base"};
struct Stats {
  double sum=0,low=1,torque=0;
  int caps=0,active=0,writes=0,diff=0,silent=0,last=0,checks=0;
};
struct Life{
  World w;
  Brain b;
  int arm,mask=0,t=0;
  const double *wx;
  const F *noise;
  Life(const double *g,int a,const double *x,const double *goals,const F*z):
    w(mj_copyModel(nullptr,orig),goals),b(g),arm(a),wx(x),noise(z){}
  Life(const Life&)=default;
  ~Life(){mj_deleteModel(w.m);}
  void set(int broken,int gain){
    mask=broken;
    auto m=w.m;
    for(int i=0;i<N;i++){
      bool bad=mask>>i&1;
      m->actuator_gear[6*i]=bad?0:1;
      m->dof_damping[6+i]=bad?10:.36;
      double r=gain==1 && (i&2)?.25:gain==2 && (i&1)?.30:gain==3?.35:1.;
      m->actuator_gainprm[mjNGAIN*i]=16*r;
      m->actuator_biasprm[mjNBIAS*i+1]=-16*r;
    }
  }
  void tick(bool pure,int i,Stats &s,vector<double>*all,vector<double>*act){
    auto p=wx+t*(D+3);
    F x[D],u[N],base[N];
    w.obs(x,p);
    double start=now();
    if(arm==3){
      F h[H],y[N];net.actor(x,h,y);
      for(int j=0;j<N;j++)u[j]=base[j]=tanhf(y[j]);
    }else b.action(net,x,noise+t*N*J,pure,u,base);
    double dt=now()-start;
    bool hit;
    double v=w.step(u,mask,p+D,hit,s.torque);
    start=now();
    if(!pure && arm!=3)b.update(v,arm<2);
    dt=(dt+(now()-start))*1000;
    bool awake=b.gate>0,different=memcmp(u,base,sizeof u)!=0;
    if(all)all->push_back(dt);
    if(act&&awake)act->push_back(dt);
    if(awake)s.last=20*(i+1);
    s.active+=awake;s.writes+=!pure&&arm<2&&awake;
    s.diff+=different;s.silent+=different&&!awake;
    s.low=min(s.low,w.d->xmat[17]);s.caps+=hit;s.sum+=v;
    s.checks+=4*__builtin_popcount(mask);
    ++t;
    assert(isfinite(v)&&isfinite(b.gate)&&isfinite(w.d->xmat[17])&&isfinite(w.d->qpos[2]));
    assert(abs(w.d->time-.02*t)<1e-6);
  }
};
using Weights=array<F,N*J>;
Weights weights(const Brain &b){
  Weights r;
  for(int i=0;i<N*J;i++)r[i]=b.cell[i/J][i%J].w;
  return r;
}
vector<double> state(const Life &a){
  auto &w=a.w;
  vector<double> x(mj_stateSize(w.m,mjSTATE_INTEGRATION));
  mj_getState(w.m,w.d,x.data(),mjSTATE_INTEGRATION);
  x.insert(x.end(),w.prev,w.prev+N);
  x.insert(x.end(),{double(w.spawned),w.gx,w.gy,double(a.t),double(a.mask)});
  x.insert(x.end(),w.d->xmat,w.d->xmat+9*w.m->nbody);
  return x;
}
string run(int seed,int arm,int test,int gain,int injury,const double*g,const double*x,const double*goals,const F*z,bool nofork){
  ostringstream out;
  out<<setprecision(17);
  Life a(g,arm,x,goals,z);
  vector<double> all,act;
  Weights old{};
  auto block=[&](Life &l,string tag,bool damaged){
    bool pure=tag!="live";
    int t=l.t;
    Stats s;
    l.w.sublow=1;
    Brain before=l.b;
    for(int i=0;i<1500;i++) l.tick(pure,i,s,!pure&&damaged?&all:nullptr,!pure&&damaged?&act:nullptr);
    if(pure){
      auto &b=l.b;
      assert(!memcmp(&before.latent,&b.latent,sizeof(Latent)) && before.mean==b.mean);
      assert(!memcmp(before.cell,b.cell,sizeof b.cell)&&!memcmp(before.ou,b.ou,sizeof b.ou)&&!memcmp(before.elig,b.elig,sizeof b.elig));
    }
    auto u=weights(before);
    double norm=0;for(auto f:u)norm+=abs(f);
    out<<names[test]<<','<<seed<<','<<arms[arm]<<','<<gain<<','<<l.mask<<','<<t/50<<','<<tag
       <<','<<s.sum<<','<<s.caps<<','<<s.low<<','<<l.w.sublow<<','<<s.active<<','<<s.writes<<','<<s.diff<<','<<s.silent
       <<','<<s.last<<','<<s.torque<<','<<s.checks<<','<<norm<<','<<abs(l.w.d->time-.02*l.t)<<'\n';
  };
  auto probe=[&](bool zero,bool swap){
    if(nofork)return;
    auto start=state(a); Brain before=a.b;
    for(int m=0;m<=int(zero)+int(swap);m++){
      Life c(a);
      assert(state(c)==start&&c.w.d!=a.w.d&&c.w.m!=a.w.m&&c.noise==a.noise&&c.wx==a.wx&&c.w.goals==a.w.goals);
      assert(!memcmp(&c.b,&a.b,offsetof(Brain,sense)+offsetof(Sensor,valid)+1));
      if(m)for(int i=0;i<N*J;i++)c.b.cell[i/J][i%J].w=m==1?0:old[i];
      block(c,m==0?"P":m==1?"Z":"old",true);
      assert(state(a)==start&&!memcmp(&before,&a.b,offsetof(Brain,sense)+offsetof(Sensor,valid)+1));
    }
  };
  for(int t=0;t<(test==ABA?510:330);t+=30){
    bool damage=t>=60&&(test==ABA?(t<240||(t>=270&&t<450)||t>=480):(t<300||test==Crawler));
    if(test==ABA&&(t==240||t==450)){
      if(t==240)old=weights(a.b);
      probe(t==240,false);
    }
    int mask=test==ABA?(t==480||t<240?10:160):injury;
    a.set(damage?mask:0,damage?gain:0);
    if(test==ABA&&t==480)probe(true,true);
    if(test!=ABA&&t==270)probe(true,false);
    if((test==Front||test==Rear)&&(t==90||t==120||t==150||t==210))probe(false,false);
    block(a,"live",damage);
  }
  auto latency=[](vector<double>&v){
    sort(v.begin(),v.end());
    return v.empty()?0.:v[size_t(.99*v.size())];
  };
  out<<"@,"<<names[test]<<','<<seed<<','<<arms[arm]<<','<<gain<<','<<all.size()<<','<<act.size()<<','<<latency(all)<<','<<latency(act)<<'\n';
  return out.str();
}
extern "C" int batch(const char*path,int first,int n,int test,int gain,int cal,int nofork,const double*genes,const double*wx,const double*goals,const F*z){
  assert(orig->opt.timestep==.005&&orig->nu==N);
  int count=n*(cal?3:4),T=test==ABA?25500:16500,threads=0;
  vector<string> rows(count);
#pragma omp parallel num_threads(28)
  {
#pragma omp single
    threads=omp_get_num_threads();
#pragma omp for schedule(dynamic)
    for(int i=0;i<count;i++){
      int s=i%n,seed=first+s,arm=cal?3:i/n;
      int mix[]={10,2,40,32,10,8,40,32};
      int injury=test==Gain?0:test==Crawler?mix[(seed-3101)%8]:test==Rear?160:10;
      rows[i]=run(seed,arm,test,cal?1+i/n:gain,injury,genes+arm*P,wx+s*T*(D+3),goals+s*4096,z+s*T*N*J,nofork);
    }
  }
  if(path){
    auto fp=fopen(path,"w");assert(fp);
    for(auto &r:rows)fputs(r.c_str(),fp);
    fclose(fp);
  }
  return threads;
}
