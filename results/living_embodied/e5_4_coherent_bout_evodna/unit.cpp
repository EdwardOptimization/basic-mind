#include "stage.cpp"
using namespace Quad;
extern "C" int invariants(const double *gene){
  unsigned x=781;
  auto random=[&](){x=1664525u*x+1013904223u;return int32_t(x)/2147483648.f;};
  F noise[2*(N+J)]{},slots[K]{};
  for(int k=0;k<100000;k++){
    int mode=5+k%2;
    Bout a(gene,mode);
    for(auto &r:noise)r=random();
    for(int j=0;j<K;j++)slots[j]=j<4?1.f:0.f;
    for(auto &r:a.sense.response)r=abs(random());
    a.draw(noise,slots);
    F sq=0;
    for(auto &r:a.s.dw)for(int j=0;j<J;j++){
      sq+=r[j]*r[j];
      if(j>=4 && j<K)assert(r[j]==0);
    }
    assert(abs(sqrtf(sq)-a.s.amplitude)<2e-5f);
    F p=random(),m=random();
    Bout b=a,c=a,e=a;
    a.finish(p,m);b.finish(m,p);c.finish(p,p);e.finish(0,0);
    for(int i=0;i<N;i++)for(int j=0;j<J;j++){
      assert(a.s.base[i][j]+b.s.base[i][j]==0 && a.s.best[i][j]+b.s.best[i][j]==0);
      assert(c.s.base[i][j]==0 && c.s.best[i][j]==0 && e.s.base[i][j]==0 && e.s.best[i][j]==0);
      assert(abs(a.read(i,j))<=1.5f);
    }
  }
  for(int m:{5,6}){
    Bout a(gene,m);a.gate=a.up=1;
    a.draw(noise,slots);auto orig=a.s;
    for(int j=0;j<2*a.duration;j++){
      assert(!memcmp(orig.dw,a.s.dw,sizeof orig.dw));
      assert(!memcmp(orig.base,a.s.base,sizeof orig.base));
      assert(a.s.minus==(j>=a.duration));
      a.update(j<a.duration?.25f:0.f,true);
    }
    assert(a.s.pairs==1 && a.s.captures==(m==5));
    auto old=a.s;
    a.draw(noise,slots);
    assert(m==5?a.s.amplitude<orig.amplitude:a.s.amplitude==orig.amplitude);
    a.finish(-1,-1);
    assert(a.s.returns==(m==5) && !memcmp(old.best,a.s.best,sizeof old.best));
    a.up=.05f;a.update(0,true);assert(a.s.stops==1);
  }
  return 100000;
}
