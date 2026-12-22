#include "ordered.hpp"
#include "world.hpp"
#include <random>
using namespace infant;
mjModel* load(const char* path){
 char err[2048]{};
 auto m=mj_loadXML(path,nullptr,err,sizeof(err));
 if(!m)fprintf(stderr,"%s\n",err);
 assert(m && m->opt.cone==1 && m->opt.timestep==.005 && mj_version()==mjVERSION_HEADER && !strcmp(mj_versionString(),"4.2.0"));
 return m;
}
struct Motion{
 double x,y,k,cs;
 Motion(World &w,const Z& z,bool up){
  auto R=w.d->xmat+9;auto v=w.d->qvel;
  x=R[0]*v[0]+R[3]*v[1]+R[6]*v[2];
  y=R[1]*v[0]+R[4]*v[1]+R[7]*v[2];
  double vv=x*x+y*y,zz=z[0]*z[0]+z[1]*z[1],p=x*z[0]+y*z[1];
  k=up?2*p/(vv+zz+1e-8):0;
  cs=up?p/(sqrt(vv*zz)+1e-8):0;
 }
};
bool advance(World &w,const F* u,int mask,const double* acc,double &torque){
 double force[3]{acc[0]*w.m->body_subtreemass[1],acc[1]*w.m->body_subtreemass[1],0};
 bool dummy;w.sublow=1;
 w.step(u,mask,force,dummy,torque);
 return w.sublow>0;
}
