#include "brain.hpp"
#include <random>
#include <cassert>
using namespace infant;
extern "C" void trace(int n,int T,const float *dna,const float *x,const float *eps,const float *cmd,double *out){
  Brain b(n,dna,dna[63]!=0);
  for(int t=0;t<T;t++,x+=3*n+14,eps+=n,cmd+=5,out+=n+3){
    double v[12]; std::copy_n(eps,n,v);
    out[n]=b.tick(x,v,out,true,true,{cmd[0],cmd[1],cmd[2]},cmd[3],cmd[4]);
    out[n+1]=b.drive; out[n+2]=b.smooth;
  }
}
extern "C" void mathcheck(const float *dna,double *report){
  std::mt19937 gen(141);
  std::normal_distribution<double> norm;
  bool fb=dna[63]!=0;
  Gene g(dna,fb);
  double perm=0,mirror=0,odd=0,resp=1e10;
  for(int k=0;k<100000;k++){
    double w=norm(gen),s=norm(gen),r=norm(gen),u=norm(gen),c=norm(gen),tau=k%2?1:g.bal;
    auto a=g.change(w,s,r,u,c,tau),b=g.change(-w,-s,-r,-u,c,tau),z=g.change(0,0,0,0,c,tau);
    for(int j=0;j<3;j++){
      assert(a[j]==-b[j] && z[j]==0); odd=std::max(odd,std::abs(a[j]+b[j]));
    }
  }
  for(int h=0;h<48;h++){
    int n=std::array<int,3>{6,8,12}[h%3],p[12];
    std::iota(p,p+n,0);std::shuffle(p,p+n,gen);
    Brain a(n,dna,fb),b=a;
    for(int t=0;t<100;t++){
      float x[50],y[50];double e[12],v[12],q[12],r[12];
      for(auto &i:x)i=.15*norm(gen);
      x[3*n]+=1;
      for(auto &i:e)i=norm(gen);
      std::copy_n(x,50,y);
      for(int i=0;i<n;i++){
        v[i]=e[p[i]]; for(int j=0;j<3;j++)y[j*n+i]=x[j*n+p[i]];
      }
      Z z{.2,.65,-.2};double val=norm(gen);
      a.tick(x,e,q,true,true,z,val,1);b.tick(y,v,r,true,true,z,val,1);
      for(int i=0;i<n;i++)perm=std::max(perm,std::abs(q[p[i]]-r[i]));
    }
  }
  for(int j=0;j<4;j++){
    Brain a(8,dna,fb);
    for(auto &ch:a.a)ch.syn[16+j].w=.45;
    Brain b=a;
    float x[50]{};double e[12]{},q[12],r[12];
    int idx=24+(j<2?1+j:2+j);
    x[24]=1;x[idx]=.3f;
    a.tick(x,e,q,false,false,{},0,1); x[idx]*=-1;
    b.tick(x,e,r,false,false,{},0,1);
    mirror=std::max(mirror,std::abs(q[0]+r[0]));
    resp=std::min(resp,std::abs(q[0]));
  }
  report[0]=perm;report[1]=mirror;report[2]=resp;report[3]=odd;
}
