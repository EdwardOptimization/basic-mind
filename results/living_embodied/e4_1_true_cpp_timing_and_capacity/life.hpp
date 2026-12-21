#include "world.hpp"
static_assert(sizeof(mjtNum)==8);
constexpr int T=16500,R=28;
void run(int b,int s,const double *dna,int kind,int delay,int mode,const double *wx,
 const double*goals,const F*noise,int mask,double*r,double*tr,bool forkZ){
  World w(mj_copyModel(nullptr,orig),goals);
  Brain a(dna);a.kind=kind;a.delayed=delay;
  vector<double> lat;lat.reserve(T);
  fill_n(r,R,0.); r[12]=1;
  for(int t=0;t<T;t++){
    const double*p=wx+t*(D+3);auto z=noise+t*N*J;
    F x[D],u[N],base[N];w.obs(x,p);
    bool pure=t>=13500&&t<15000,hurt=t>=3000&&(t<15000||N==6);
    if(t==13500&&forkZ){
      World q(w);Brain h=a;
      double m1[512],m2[512];
      int size=mj_stateSize(w.m,mjSTATE_INTEGRATION);
      if(size>512)abort();
      mj_getState(w.m,w.d,m1,mjSTATE_INTEGRATION);mj_getState(q.m,q.d,m2,mjSTATE_INTEGRATION);
      if(memcmp(m1,m2,size*sizeof(double))||memcmp(q.prev,w.prev,sizeof(q.prev))||q.spawned!=w.spawned||
         q.gx!=w.gx||q.gy!=w.gy||memcmp(&h,&a,sizeof(h))||memcmp(q.d->xmat,w.d->xmat,9*w.m->nbody*sizeof(double)))abort();
      for(auto &line:h.cell)for(auto &c:line)c.w=0;
      for(int k=t;k<15000;k++){
        F obs[D],act[N],y[N];bool cap;
        auto wind=wx+k*(D+3);q.obs(obs,wind);
        h.action(net,obs,noise+k*N*J,true,act,y);
        r[24]+=q.step(act,mask,wind+D,cap,r[11]);r[25]+=cap;
        r[26]+=q.d->xmat[17]<=0;
      }
      r[24]*=1000./1500;
      mj_deleteModel(q.m);
    }
    double start=now();
    bool last=a.prev.gate>0;
    if(mode==2){
      F h[H],y[N];net.actor(x,h,y);
      for(int i=0;i<N;i++)u[i]=base[i]=tanhf(y[i]);
    } else a.action(net,x,z,pure,u,base);
    double dt=now()-start;
    bool hit;
    double v=w.step(u,hurt?mask:0,p+D,hit,r[11]);
    start=now();
    bool wrote=mode==2?false:a.update(v,x,pure,mode==0);
    dt+=now()-start;
    bool awake=a.gate>0,diff=memcmp(u,base,sizeof(u))!=0;
    if(t>=3000&&t<13500&&(awake||(delay&&last)))lat.push_back(dt*1e3);
    if(tr){
      auto row=tr+t*(2*N+16);
      row[0]=v;row[1]=hit;row[2]=w.d->xmat[17];row[3]=a.gate;
      row[8]=dt*1e3;copy_n(w.d->qpos,3,row+9);row[15]=wrote;
      copy_n(u,N,row+16);copy_n(base,N,row+16+N);
    }
    if(t<1500){r[0]+=v;r[1]+=awake;r[2]+=diff;r[23]+=wrote;}
    else if(t<3000)r[3]+=awake;
    if(t>=15000&&N==8){
      if(awake)r[4]=(t-14999)*20;
      r[5]+=!awake&&diff;
    }
    if(pure){r[6]+=v;r[7]+=hit;r[16]+=awake;r[27]+=wrote;}
    if(t>=12000&&t<15000)r[8]+=v;
    if(t>=12000&&t<13500)r[22]+=v;
    if(t>=4500&&t<6000)r[9]+=v;
    if(w.d->xmat[17]<=0){r[10]=1;r[21]+=t<3000;}
    r[12]=min(r[12],w.d->xmat[17]);
    if(t>=3000&&t<15000){r[13]+=hit;r[14]+=awake;r[17]+=v;}
    if(!isfinite(v)||!isfinite(a.gate)||!isfinite(w.d->qpos[2]))abort();
    r[20]+=(!awake&&diff);
  }
  for(int i:{0,6,9,22})r[i]*=1000./1500;
  r[8]*=1000./3000;r[17]*=1000./12000;
  if(!lat.empty()){
    auto it=lat.begin()+size_t(.99*lat.size());nth_element(lat.begin(),it,lat.end());r[15]=*it;
  }
  r[19]=abs(w.d->time-330.);
  mj_deleteModel(w.m);
}
