#include "brain.hpp"
#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <omp.h>
#include <cstring>
#include <chrono>
#include <cstdio>
using namespace infant;
static_assert(mjVERSION_HEADER==4002000 && sizeof(mjtNum)==8);
#ifdef NDEBUG
#error Require assertions
#endif
struct Digest {
 SHA256_CTX c;
 Digest(){assert(SHA256_Init(&c));}
 template<typename T>void add(const T* a,int n){assert(SHA256_Update(&c,a,sizeof(T)*n));}
 void finish(unsigned char* out){assert(SHA256_Final(out,&c));}
};
struct World {
 mjModel *m;
 mjData *d;
 int n;
 Brain b;
 double last[24]{},prevK=0;
 int checks=0;
 World(mjModel *base,const float *dna,int arm,int cap):
 m(mj_copyModel(nullptr,base)),d(mj_makeData(m)),n(m->nu),b(n,dna,arm,cap){
   mj_resetData(m,d);mj_forward(m,d);
 }
 World(const World& w):m(mj_copyModel(nullptr,w.m)),d(mj_makeData(m)),n(w.n),b(w.b),prevK(w.prevK){
   mj_copyData(d,m,w.d);std::copy_n(w.last,n,last);
 }
 ~World(){mj_deleteData(d);mj_deleteModel(m);}
 void injury(int mask){
   for(int j=0;j<n;j++){
     bool cut=mask&(1<<j);
     m->actuator_gear[j*6]=cut?0.:1.;
     assert(m->dof_damping[6+j]==.024);
   }
 }
 void obs(double*x){
   for(int i=0;i<n;i++){x[i]=d->qpos[7+i];x[n+i]=d->qvel[6+i];x[2*n+i]=last[i];x[3*n+i]=d->qfrc_constraint[6+i];}
   double R[9];mju_quat2Mat(R,d->qpos+3);
   double*y=x+4*n;
   mju_mulMatVec3(y,R,d->qvel+3);
   for(int j=0;j<3;j++){y[j+3]=d->qpos[j];y[j+6]=-R[6+j];}
   y[9]=d->qvel[0];y[10]=d->qvel[1];
 }
 bool up(){
   auto q=d->qpos;
   return q[0]*q[0]+q[1]*q[1]<.007225&&q[2]>.015&&q[2]<.135;
 }
 void step(int mask,Digest& h){
   for(int j=0;j<n;j++){assert(std::isfinite(last[j]));d->ctrl[j]=.32*last[j];}
   for(int i=0;i<4;i++){
     mj_step(m,d);
     for(auto &w:d->warning)assert(!w.number);
     for(int j=0;j<n+6;j++){
       assert(std::isfinite(d->qpos[j])&&std::isfinite(d->qvel[j])&&std::isfinite(d->qacc[j])&&std::isfinite(d->qfrc_actuator[j]));
       if(j>=6 && (mask&(1<<(j-6)))){assert(d->qfrc_actuator[j]==0.);checks++;}
     }
     assert(std::isfinite(d->qpos[n+6]));
     h.add(d->qfrc_constraint+6,n);h.add(d->qpos,n+7);h.add(d->qvel,n+6);h.add(d->qfrc_actuator+6,n);
   }
 }
};
void frozen(const Brain &b,const Brain &ref,bool pure){
 #define SAME(f) assert(!memcmp(&b.f,&ref.f,sizeof(b.f)))
 SAME(value);SAME(Vt);
 for(int j=0;j<b.n;j++){
   SAME(a[j].syn);
   if(pure){SAME(a[j].velocity);SAME(a[j].force);SAME(a[j].color);SAME(a[j].r);SAME(a[j].out_ema);SAME(a[j].prev);SAME(a[j].q);SAME(a[j].power);SAME(a[j].cross);}
 }
 if(pure){
   SAME(center);SAME(beta);SAME(nov);SAME(cooldown);SAME(active);SAME(imu);SAME(self_rms);SAME(other_rms);SAME(smooth);SAME(baseline);
 }
 #undef SAME
}
using Clock=std::chrono::steady_clock;
constexpr int F=12;
struct Episode {
 int mode, n, off=0, seg=0;
 const double *targets,*eps;
 double *metrics,*series;
 int *ns;
 unsigned char *hash;
 static int upper(const World &w){
   double R[9]; mju_quat2Mat(R,w.d->qpos+3);
   for(int j=0;j<3;j++)if(std::abs(R[6+j])>=.9)return (j+1)*(R[6+j]>0?1:-1);
   return 0;
 }
 void bout(World &w,int id,int L,int skip,int noise0,int mask=0,bool read=false){
   Digest h; auto &b=w.b;
   double U=0,K=0,C=0,work=0;
   int before=w.checks, first=upper(w), face=first, flips=0;
   Z goal,z;
   std::copy_n(targets+id*3,3,goal.begin());
   for(int j=0;j<3;j++)z[j]=goal[j]*(mode==2?-1.:mode==3?2.:1.);
   for(int t=0;t<L;t++,off++){
     double x[107]{},zero[24]{};
     w.obs(x);
     auto y=x+4*n;
     int up=w.up();
     U+=up;
     double dot=mju_dot3(y,goal.data()),vv=mju_dot3(y,y),zz=mju_dot3(goal.data(),goal.data());
     if(t>=skip && up){
       K+=2.*dot/(vv+zz+1e-8);
       if(vv>0)C+=dot/std::sqrt(vv*zz);
     }
     double *s=series+7*off;
     std::copy_n(y,3,s);s[3]=up;s[6]=upper(w);
     if(up && s[6]){if(face && face!=s[6])flips++;face=int(s[6]);}
     if(mode==3)for(int k=0;k<3;k++)y[k]*=2;
     auto start=Clock::now();
     b.tick(x,read?zero:eps+24*(noise0+t),w.last,!read,!read&&mode!=1,z,0.);
     ns[off]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
     s[4]=b.active;s[5]=b.remodel_total;work+=s[5];
     if(read||mode==1)assert(!s[5]);
     h.add(x,4*n+11);h.add(w.last,n);h.add(s,7);
     w.step(mask,h);
   }
   double *r=metrics+F*seg;
   r[0]=U/L;r[1]=K/(L-skip);r[2]=C/(L-skip);
   r[3]=r[1]>=.2 && r[2]>=.5;r[4]=b.active;r[5]=work;
   r[6]=w.checks-before;r[7]=id;r[8]=L;r[9]=first;r[10]=upper(w);r[11]=flips;
   assert(r[6]==__builtin_popcount(mask)*4*L);
   h.add(r,F);h.finish(hash+32*seg++);
 }
};
extern "C" void evaluate(const char* path,int n,int count,int exam,int heavy,const int* jobs,const float *dna,const double* targets,
 const int *order,const double* noise,double* out,double *series,int *ns,unsigned char *sha){
 assert(mj_version()==mjVERSION_HEADER&&(n==16||n==20||(exam&&n==24)));
 char err[2000]{};
 auto base=mj_loadXML(path,nullptr,err,sizeof(err));
 assert(base && base->nu==n && base->opt.cone==1 && base->opt.iterations==24 && base->opt.timestep==.005 && std::abs(base->body_mass[1]-(heavy?.09:.06))<1e-12);
 int N=exam==2?11:(exam?42:30),T=exam==2?6000:(exam?11900:7500);
 #pragma omp parallel for schedule(dynamic,1) num_threads(16)
 for(int j=0;j<count;j++){
   auto p=jobs+6*j;
   int arm=p[0],cap=p[1],mode=p[2],seed=p[3],g=p[4],mask=p[5];
   World w(base,dna+G*g,arm,cap);
   auto ids=order+seed*(exam==2?1:(exam?42:30));
   Episode e{mode,n,0,0,targets,noise+seed*9100*24,out+F*j*N,series+7*j*T,ns+j*T,sha+j*N*32};
   if(!exam){
     for(int k=0;k<30;k++)e.bout(w,ids[k],k<12?400:150,k<12?20:10,e.off);
   }else if(exam==1){
     Brain virgin=w.b;
     for(int k=0;k<14;k++)e.bout(w,ids[k],500,20,e.off);
     for(int k=14;k<28;k++)e.bout(w,ids[k],150,10,e.off);
     if(mode==1)frozen(w.b,virgin,false);
     for(int k=28;k<42;k++){
       World clone(w);
       e.bout(clone,ids[k],200,0,0,0,true);
       frozen(clone.b,w.b,true);
     }
   }else{
     assert(mask && __builtin_popcount(mask)==3+(n>16));
     e.bout(w,*ids,1000,0,0);
     for(int branch=0;branch<2;branch++){
       World cut(w);
       e.mode=branch;
       cut.injury(mask);
       for(int k=0;k<3;k++)e.bout(cut,*ids,500,0,1000+k*500,mask);
       cut.injury(0);
       for(int k=0;k<2;k++)e.bout(cut,*ids,500,0,2500+k*500);
       if(branch)frozen(cut.b,w.b,false);
     }
   }
   assert(e.off==T && e.seg==N);
 }
 mj_deleteModel(base);
}
