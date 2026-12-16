// Forward differential test against the *sealed* scalar operator. Only the
// externally specified 16-receptor geometry and bookkeeping placement differ.
#define tide ancestor
#include "../phase8c/kernel.hpp"
#undef tide
#undef HD
#define UNTIED 0
#include "kernel.hpp"
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <cassert>
using namespace tide;
static_assert(sizeof(Edge)==sizeof(ancestor::Edge));
static_assert(offsetof(Cell,flow_ema)==sizeof(ancestor::Cell));
static_assert(sizeof(Sense)==sizeof(ancestor::Sense));
int main(){
    static Pool p;static ancestor::Pool old;
    U key=38816;I next[4],prior[4];int calls=0,hops=0;
    for(int life=0;life<64;life++){
        germ(p,roll(key));DNA g{};
        for(auto& v:g.x)v=int(roll(key)%256)-128;
        int bill=0;
        for(int n=1;n<=16;n++){
            if(n>1){int j=roll(key)%(n-1);divide_cell(p,p.z[j],j,bill,BIRTH,g.x);}
            old.n=p.n;
            for(int i=0;i<n;i++){
                p.z[i].ca_max=roll(key)%1025;
                std::memcpy(&old.z[i],&p.z[i],sizeof(ancestor::Cell));
            }
            exchange(p,Intact);ancestor::exchange(old,ancestor::Intact);hops++;
            for(int t=0;t<4;t++){
                Sense f{};f.noise=roll(key);f.quantum=4+int(roll(key)%4);
                for(auto& r:f.x)for(auto& x:r)x=int(roll(key)%3073)-1536;
                ancestor::Sense h;std::memcpy(&h,&f,sizeof(f));
                int de=int(roll(key)%4097)-2048,e=roll(key)%420,level=roll(key)%2700;
                for(int i=n-1;i>=0;i--){
                    integrate(p.z[i],g.x,p,f,de,Intact,next,e,level,nullptr);
                    ancestor::integrate(old.z[i],g.x,old,h,de,ancestor::Intact,prior,e,level,nullptr);
                    assert(!memcmp(next,prior,sizeof next));
                    assert(!memcmp(&p.z[i],&old.z[i],sizeof(ancestor::Cell)));
                    for(int k=0;k<4;k++)p.z[i].s[k]=old.z[i].s[k]=next[k];
                    calls++;
                }
            }
        }
    }
    printf("{\"old_bytes\":%zu,\"edge_bytes\":%zu,\"cell_comparisons\":%d,\"exchange_comparisons\":%d,\"delta\":0}\n",
           sizeof(ancestor::Cell),sizeof(Edge),calls,hops);
}
