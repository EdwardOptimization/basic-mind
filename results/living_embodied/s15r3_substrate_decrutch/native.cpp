#include "life.hpp"
#include <random>
extern "C" void evaluate(int exam,int count,const int *jobs,const float *genes,
 const double *noise,const double *wind,const double *intent,const double *goals,
 double *out,Record *rec,double *probe,double *timing){
  for(int f=0;f<4+exam;f++) model(f);
  omp_set_dynamic(0);
  #pragma omp parallel for schedule(dynamic,1) num_threads(32)
  for(int i=0;i<count;i++){
    assert(omp_get_num_threads()==32);
    auto j=jobs+5*i;
    int k=j[3];
    assert(j[0]>=0 && j[0]<4 && j[1]<4+exam && k<(exam?32:8));
    runlife(j[0],j[1],genes+60*j[2],exam,j[4],noise+62*16500*k,wind+990*k,
      intent+165*k,goals+4096*k,out+4*i,rec+330*i,probe+48*i,
      timing+(exam?20700:16500)*i);
  }
}
extern "C" void sequence(int n,int arm,int T,const float *dna,const float *x,
 const double *eps,const float *cmd,double *out){
  Brain b(n,dna,arm);
  for(int t=0;t<T;t++){
    b.tick(x,eps,out,true,true,{cmd[0],cmd[1],cmd[2]},cmd[3]);
    x+=3*n+14; eps+=n; out+=n; cmd+=4;
  }
}
extern "C" void algebra(const float *dna,int arm,double *res){
  std::mt19937 gen(790+arm);
  std::normal_distribution<double> norm;
  auto randn=[&](){return norm(gen);};
  Gene g(dna,arm);
  for(int t=0;t<100000;t++){
    double w=randn(),s=randn(),r=randn(),e=randn(),c=2*gate(randn()),tau=t%2?1:g.bal;
    auto a=g.change(w,s,r,e,c,tau),b=g.change(-w,-s,-r,-e,c,tau),z=g.change(0,0,0,0,c,tau);
    for(int k=0;k<3;k++)assert(a[k]==-b[k] && z[k]==0.);
  }
  for(int axis=0;axis<4;axis++){
    double o[2][8]{},eps[8]{};
    for(int k=0;k<2;k++){
      Brain b(8,dna,arm); b.a[0].syn[16+axis].w=1;
      float x[38]{};x[24+(axis<2?axis+1:axis+2)]=k?.5f:-.5f;
      b.tick(x,eps,o[k],false,false,{},0.);
    }
    assert(o[1][0]>0 && abs(o[0][0]+o[1][0])<1e-12);
    res[0]=max(res[0],abs(o[0][0]+o[1][0]));
  }
  for(int test=0;test<48;test++){
    int n=test%2?8:6,p[8]={0,1,2,3,4,5,6,7};
    shuffle(p,p+n,gen);
    Brain a(n,dna,arm),b=a;
    for(int t=0;t<100;t++){
      float x[38]{},y[38]{};double e[8]{},f[8]{},u[8],v[8];
      for(int j=0;j<3*n+14;j++)y[j]=x[j]=.15*randn();
      for(int j=0;j<n;j++)e[j]=randn();
      for(int j=0;j<n;j++){
        f[j]=e[p[j]];
        for(int h=0;h<3;h++)y[h*n+j]=x[h*n+p[j]];
      }
      Z z{.3,.4,-.6};double d=-sqrt(sq(instant(x+3*n),z));
      a.tick(x,e,u,true,true,z,d);b.tick(y,f,v,true,true,z,d);
      for(int j=0;j<n;j++){
        double err=abs(v[j]-u[p[j]]);
        assert(err<1e-10);res[1]=max(err,res[1]);
      }
    }
  }
}
