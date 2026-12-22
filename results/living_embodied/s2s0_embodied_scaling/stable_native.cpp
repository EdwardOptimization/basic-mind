#include "stable_common.hpp"
#include <openssl/sha.h>
#include <memory>
struct Life:World{
  Brain b;
  double last[12]{},torque=0;
  Life(mjModel*m,int a,int cap,const float*dna):World(mj_copyModel(nullptr,m),nullptr),b(N,dna,a,cap){
    assert(N<=12&&m->nq==N+7&&m->nv==N+6);
  }
  Life(const Life& a):World(a),b(a.b){
    copy_n(a.last,N,last);
    assert(!memcmp(a.d->qpos,d->qpos,m->nq*sizeof(double)));
    assert(!memcmp(a.d->qvel,d->qvel,m->nv*sizeof(double)));
  }
  // Same one-tick actuator delay and local sensor bus as World, FP64 throughout.
  void observe(double*x){
    auto v=d->qvel,R=d->xmat+9;
    for(int i=0;i<N;i++){
      x[i]=d->qpos[7+i];x[N+i]=.05*v[6+i];x[2*N+i]=last[i];
    }
    auto y=x+3*N;y[0]=R[8];
    for(int i=0;i<3;i++){
      y[1+i]=-R[6+i];y[4+i]=.2*v[3+i];
      y[7+i]=R[i]*v[0]+R[3+i]*v[1]+R[6+i]*v[2];
    }
    y[10]=d->qpos[2];
  }
  bool move(double *u,int mask,const double*acc){
    for(int i=0;i<N;i++){
      d->ctrl[i]=last[i]*.68;last[i]=u[i];
      m->actuator_gear[6*i]=((mask>>i)&1)?0.:1.;
      m->dof_damping[6+i]=((mask>>i)&1)?10.:.36;
    }
    bool up=true;
    for(int k=0;k<4;k++){
      for(int j=0;j<2;j++)d->xfrc_applied[6+j]=m->body_subtreemass[1]*acc[j];
      mj_step(m,d);
      assert(isfinite(d->xmat[17])&&isfinite(d->qpos[0]));
      up=up&&d->xmat[17]>0.;
      steps++;
      if(mask)for(int i=0;i<2;i++){
        assert(d->qfrc_actuator[6+i]==0.);
        torque=max(torque,abs(d->qfrc_actuator[6+i]));checks++;
      }
    }
    return up;
  }
};
void life(mjModel*m,int arm,int cap,const float*dna,int mode,bool exam,const double*seq,const double*eps,
          double* bouts,double*series,unsigned char*hash,float*timing){
  Life parent(m,arm,cap,dna);
  unique_ptr<Life> clone;
  SHA256_CTX ctx;
  int t=0;
  const int n=parent.N;
  for(int j=0;j<(exam?96:40);j++){
    bool read=exam&&j>=64;
    if(j==64)clone.reset(new Life(parent));
    if(j==0||j==(exam?32:16)||j==64)assert(SHA256_Init(&ctx));
    Life&w=read?*clone:parent;
    Brain&b=w.b;
    auto cmd=seq+4*j;
    Z z{cmd[0],cmd[1],0}, target=z;
    if(mode==3)target={-z[1],z[0],0};
    if(mode==4)target={2*z[0],2*z[1],0};
    int len=read?200:j<(exam?32:16)?375:125;
    auto row=bouts+16*j;
    int mask=mode==1&&t>=6000&&t<12000?3:0;
    double x[50]{},act[12]{};
    int checks=w.checks;
    for(int l=0;l<len;l++,t++){
      w.observe(x);
      double start=now();
      b.tick(x,eps+12*t,act,!read,!read&&mode!=2,target,0.);
      timing[t]=float((now()-start)*1.e6);
      assert(!read||b.remodel_total==0.);
      bool up=w.move(act,mask,cmd+2);
      Motion v(w,z,up);
      assert(isfinite(v.k)&&abs(v.k)<=1.);
      row[0]+=up;
      if(l>=20){
        row[1]+=v.k;row[2]+=v.cs;
        row[l<60?3:4]+=v.k;
      }
      row[5]+=b.remodel_total*n;row[6]=b.active;
      row[7]+=b.active;
      if(exam){
        series[3*t]=b.active;series[3*t+1]=b.remodel_total*n;series[3*t+2]=v.k;
      }
      double stats[]={v.k,v.cs,double(up),double(b.active),b.remodel_total,double(mask),b.E,b.nov};
      assert(SHA256_Update(&ctx,stats,sizeof stats));
      assert(SHA256_Update(&ctx,act,n*sizeof(double)));
      assert(SHA256_Update(&ctx,w.d->qpos,w.m->nq*sizeof(double)));
      assert(SHA256_Update(&ctx,w.d->qvel,w.m->nv*sizeof(double)));
    }
    row[0]/=len;row[1]/=len-20;row[2]/=len-20;row[3]/=40;row[4]/=len-60;row[7]/=len;
    row[8]=row[2]>=.5&&row[1]>=.2;
    row[9]=w.checks-checks;row[10]=w.torque;row[11]=len;
    copy_n(cmd,4,row+12);
    assert(row[9]==(mask?8*len:0));
    if(j==(exam?31:15)||j==(exam?63:39)||j==95){
      for(auto& c:b.a)assert(SHA256_Update(&ctx,c.syn,sizeof c.syn));
      assert(SHA256_Final(hash,&ctx));hash+=32;
    }
  }
  assert(t==(exam?22400:9000));
  if(exam){
    auto& c=clone->b;
    assert(c.active==parent.b.active && !memcmp(c.center,parent.b.center,sizeof c.center));
    for(int i=0;i<n;i++)assert(!memcmp(c.a[i].syn,parent.b.a[i].syn,sizeof c.a[i].syn));
  }
}
extern "C" void evaluate(const char*path,int count,int exam,int arm,int cap,int mode,const float*dna,
 const double*seq,const double*eps,double*bouts,double*series,unsigned char*hash,float*timing){
  auto m=load(path);
  int T=exam?22400:9000,L=exam?96:40;
  #pragma omp parallel for schedule(dynamic) num_threads(32)
  for(int i=0;i<count;i++){
    life(m,arm,cap,dna+72*i,mode,exam,seq+i*L*4,eps+i*T*12,bouts+i*L*16,
        series+(exam?i*T*3:0),hash+i*(exam?96:64),timing+i*T);
  }
  mj_deleteModel(m);
}
