#define MODEL_PATH "raw/quad.xml"
#define NET_PATH "raw/net.bin"
#include "world.hpp"
#include <memory>
#include <type_traits>
static_assert(std::is_trivially_copyable_v<Brain>);
enum Mode {Pre,Pure,Noise,Live,Resume,Zero,Kick,Anneal,Reference,Frozen};
struct Life {
  World w;
  Brain brain;
  const double *weather;
  const F *noise;
  int t=0, last=0, mask;
  double torque=0, low=1;
  Life(const double* dna,const double *wx,const double *goals,const F* ou,int mask):
    w(mj_copyModel(nullptr,orig),goals),brain(dna),weather(wx),noise(ou),mask(mask){}
  Life(const Life& a)=default;
  ~Life(){mj_deleteModel(w.m);}
  double tick(Mode mode,double* r=nullptr) {
    auto p=weather+t*(D+3);
    auto z=noise+t*N*J;
    auto d=w.d;
    auto &b=brain;
    F x[D],u[N],base[N];
    w.obs(x,p);
    auto R=d->xmat+9;
    double yaw=atan2(R[3],R[0]),err=remainder(atan2(w.gy-d->qpos[1],w.gx-d->qpos[0])-yaw,2*M_PI);
    bool adapt=t<13500 || mode==Resume || mode==Reference;
    bool ou=adapt || mode==Noise || mode==Live || (mode==Kick&&t>=13750&&t<13800);
    F amp=mode==Anneal&&t<13500 ? (13500-t)/1000.f : 1.f;
    if(mode==Frozen) {
      F h[H],y[N];net.actor(x,h,y);
      for(int i=0;i<N;i++)u[i]=tanhf(y[i]);
    } else if(mode==Reference) b.action(net,x,z,false,u,base);
    else b.fork_action(net,x,z,!ou,u,base,!adapt,amp);
    bool hit;
    double tau=0;
    double vel=w.step(u,t>=3000?mask:0,p+D,hit,tau);
    torque=max(torque,tau);
    if(hit)last=t+1;
    if(mode!=Frozen) {
      if(adapt)b.update(vel,true);
      else if(mode==Live)b.frozen_write(vel,true);
    }
    low=min(low,d->xmat[17]);
    if(!isfinite(vel)||!isfinite(b.gate)||!isfinite(d->qpos[2])) abort();
    if(r){
      r[0]=vel*1000;r[1]=1000*hypot(d->qvel[0],d->qvel[1]);
      r[2]=abs(err)*180/M_PI;
      r[3]=50*remainder(atan2(R[3],R[0])-yaw,2*M_PI);
      r[4]=hit;r[5]=(t+1-last)*.02;
      int feet=0;
      for(int j=0;j<d->ncon;j++){
        auto &c=d->contact[j];
        int g=max(c.geom[0],c.geom[1]);
        if(min(c.geom[0],c.geom[1])==0 && g>=3 && g<=9 && g%2 && c.efc_address>=0)feet|=1<<((g-3)/2);
      }
      r[6]=__builtin_popcount(feet)*.25;
      int sat=0,near=0,slots=0;
      double pow=0;
      for(int i=0;i<N;i++){
        if(!(mask>>i&1))sat+=abs(d->actuator_force[i])>=4.-1e-10;
        double v=0;
        for(int j=0;j<J;j++){
          v+=double(b.pre[i][j])*b.ou[i][j];
          double wt=b.cell[i][j].w;
          near+=abs(wt)>=1.49;
          r[16+i*J+j]=wt;
        }
        pow+=v*v;
      }
      if(b.gate>0)for(int j=0;j<K;j++)if(b.pre[0][j]>0)slots|=1<<j;
      r[7]=double(sat)/(N-__builtin_popcount(mask));
      r[8]=ou?b.gate*b.sigma*amp*sqrt(pow):0;
      r[9]=b.gate>0;r[10]=slots;r[11]=double(near)/(N*J);r[12]=tau;
      r[13]=R[8];r[14]=low;r[15]=b.mean;
    }
    t++;
    return vel;
  }
  void weights(double *r){
    for(int i=0;i<N;i++)for(int j=0;j<J;j++)r[i*J+j]=brain.cell[i][j].w;
  }
};
struct Compare {
  double maxerr=0; int neq=0;
  template<class T> void check(const T*a,const T*b,int n){
    if(memcmp(a,b,n*sizeof(T))==0)return;
    neq++;
    for(int i=0;i<n;i++)maxerr=max(maxerr,abs(double(a[i])-double(b[i])));
  }
  void state(const Life &a,const Life &b,bool full){
    auto &u=a.w;auto &v=b.w;
    double x[512],y[512];
    int n=mj_stateSize(u.m,mjSTATE_INTEGRATION);
    if(n>512)abort();
    mj_getState(u.m,u.d,x,mjSTATE_INTEGRATION);mj_getState(v.m,v.d,y,mjSTATE_INTEGRATION);
    check(x,y,n);check(u.d->xmat,v.d->xmat,9*u.m->nbody);check(u.prev,v.prev,N);
    check(&u.spawned,&v.spawned,1);check(&u.gx,&v.gx,1);check(&u.gy,&v.gy,1);
    check(&a.t,&b.t,1);check(&a.last,&b.last,1);
    check(u.m->actuator_gear,v.m->actuator_gear,6*N);check(u.m->dof_damping,v.m->dof_damping,6+N);
    if(a.noise!=b.noise||a.weather!=b.weather||u.goals!=v.goals)abort();
    if(full){
      auto &c=a.brain;auto &d=b.brain;
      // All fields are floats except Sensor.valid and its trailing padding.
      static_assert(offsetof(Brain,sense)+offsetof(Sensor,valid)==sizeof(Brain)-4);
      F f[sizeof(Brain)/4],g[sizeof(Brain)/4];
      memcpy(f,&c,sizeof(c));memcpy(g,&d,sizeof(d));
      check(f,g,sizeof(c)/4-1);check(&c.sense.valid,&d.sense.valid,1);
    }
  }
};
extern "C" void audit(int n,const double *genes,const double *wx,const double *goals,const F *noise,const int *mask,
                      double *windows,double *starts,double *checks,double *pairs){
#pragma omp parallel for num_threads(24) schedule(dynamic)
 for(int l=0;l<n;l++){
   auto gen=genes+l*P;auto x=wx+l*16500*(D+3);auto g=goals+l*4096;auto z=noise+l*16500*N*J;
   Life a(gen,x,g,z,mask[l]),ref(gen,x,g,z,mask[l]),base(gen,x,g,z,mask[l]);
   auto q=checks+12*l;
   Compare health,storm,clone,original;
   auto start=[&](int m){return starts+(l*8+m)*N*J;};
   auto row=[&](int m,int i){return windows+((l*8+m)*1500+i)*(16+N*J);};
   unique_ptr<Life> anneal;
   for(int i=0;i<13500;i++){
     if(i==12000)a.weights(start(0));
     if(i==12500&&mask[l]==10){anneal.reset(new Life(a));clone.state(*anneal,a,true);}
     double v=a.tick(Pre,i>=12000?row(0,i-12000):nullptr);
     double vr=ref.tick(Reference);
     original.check(&v,&vr,1);
     if(i<3000){
       double vb=base.tick(Frozen);auto &cmp=i<1500?health:storm;
       cmp.state(a,base,false);cmp.check(&v,&vb,1);
     }
   }
   original.state(a,ref,true);
   q[0]=health.maxerr;q[1]=health.neq;q[2]=storm.maxerr;q[3]=storm.neq;
   q[4]=original.maxerr;q[5]=original.neq;
   q[8]=a.torque;
   for(int m=1;m<=(mask[l]==10?7:5);m++){
     Life branch(m==Anneal?*anneal:a);
     clone.state(branch,m==Anneal?*anneal:a,true);
     if(m==Zero)for(auto &line:branch.brain.cell)for(auto &c:line)c.w=0;
     while(branch.t<13500)branch.tick(Anneal);
     branch.weights(start(m));
     for(int i=0;i<1500;i++){
       double v=branch.tick(Mode(m),row(m,i));
       if(m==Resume){
         double vr=ref.tick(Reference);
         Compare cmp;cmp.state(branch,ref,true);cmp.check(&v,&vr,1);
         auto pair=pairs+2*(l*1500+i);
         pair[0]=cmp.maxerr;pair[1]=cmp.neq;
       }
     }
     q[8]=max(q[8],branch.torque);
     q[9]=max(q[9],abs(branch.w.d->time-300));
     if(m!=Resume){
        if(memcmp(&a.brain.latent,&branch.brain.latent,sizeof(Latent))&&m!=Anneal)q[10]++;
        if(a.brain.mean!=branch.brain.mean&&m!=Anneal)q[10]++;
     }
   }
   q[6]=clone.maxerr;q[7]=clone.neq;q[11]=ref.torque;
 }
}
