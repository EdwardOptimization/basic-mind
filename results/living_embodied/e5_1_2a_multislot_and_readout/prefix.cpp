#include "stage.cpp"
// Replay only the already evaluated healthy block; record the event ordering.
extern "C" void prefix(const double *g,const double *wx,const double *goals,const F *z,double *out){
 Life a(g,1,wx,goals,z);
 a.set(0,0);
 Stats stats;
 out[0]=out[1]=-1;
 for(int i=0;i<1500;i++){
   a.tick(false,i,stats,nullptr,nullptr);
   if(a.w.d->xmat[17]<=0 && out[0]<0)out[0]=20*(i+1);
   if(a.b.gate>0 && out[1]<0)out[1]=20*i;
 }
 out[2]=stats.active;out[3]=stats.sum;out[4]=stats.low;
}
