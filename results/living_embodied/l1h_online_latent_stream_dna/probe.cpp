#include "brain.cpp"
extern "C" void checkrule(float*p,double*out){
 Brain b(p,0,0,404);
 mt19937 draw(992);
 normal_distribution<double> normal;
 for(int j=0;j<100000;j++){
  double a=normal(draw),e=normal(draw),x=normal(draw),w=normal(draw);
  double v=b.local(a,e,x,w);
  out[0]=max(out[0],abs(v+b.local(-a,e,x,w)));
  out[1]=max(out[1],abs(v+b.local(a,-e,x,w)));
  out[2]=max({out[2],abs(b.local(0,e,x,w)),abs(b.local(a,0,x,w))});
 }
}
extern "C" void checkstream(float*p,int seed,double*logs,double*out){
 Brain b(p,0,0,50000+seed);
 Projection first;
 double saved[40];
 for(int t=0;t<16500;t++){
  double*r=logs+65*t;
  float x[38],u[8];copy_n(r+11,38,x);
  bool frozen=b.frozen;
  bool test=t>=13500&&t<15000;
  if(t==13500)copy_n(b.w,40,saved);
  b.act(x,u,test);b.update(r[0],test);
  if(!frozen&&b.frozen)first=b.Q;
  if(b.frozen&&(first.n!=b.Q.n||memcmp(first.q,b.Q.q,sizeof(first.q))||memcmp(first.mean,b.Q.mean,sizeof(first.mean))||memcmp(first.var,b.Q.var,sizeof(first.var))))out[0]++;
  if(test&&memcmp(saved,b.w,sizeof(saved)))out[1]++;
  if(t<1500)for(double v:b.w)out[2]+=v!=0;
  for(int i=0;i<8;i++)out[3]+=u[i]!=r[49+i];
  if(t==1499){
   for(int j=0;j<3;j++)for(int k=0;k<3;k++){
    double dot=0;for(int l=0;l<128;l++)dot+=b.Q.q[j][l]*b.Q.q[k][l];
    out[4]=max(out[4],abs(dot-(k==j)));
   }
   out[5]=b.Q.captured/b.Q.energy;
  }
 }
}
