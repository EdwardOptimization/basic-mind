#include <initializer_list>
// Controlled electrophysiology. Measure loss of ONE incident dendrite at
// the actual summing junction, before the leak gate. No offspring or score.
#include "match.hpp"
#include <cstdio>
#include <cassert>
#include <omp.h>
using namespace tide;
struct Record {L syn,active,corr,weights,multi,up,down;};
void observe(const Pool& p,Record& r){
    for(int i=0;i<p.n;i++){
        auto& c=p.z[i];int parts[FAN][4]={},acc[4]={};
        for(int j=0;j<c.degree;j++){
            auto& e=c.in[j];auto& b=p.z[e.src];int f=1;
#if !LEGACY
            int q=0;for(auto w:e.weight)q+=ab(w);f=resistance(q/4);
#endif
            for(int k=0;k<4;k++)for(int h=0;h<4;h++)
                parts[j][k]+=f*e.weight[4*k+h]*b.s[h];
            for(int k=0;k<4;k++)acc[k]+=parts[j][k];
        }
        for(int j=0;j<c.degree;j++){
            auto& e=c.in[j];auto& b=p.z[e.src];
            if(b.na||b.no)continue;
            int effective=0,trace=0;
            for(int k=0;k<4;k++){
#if LEGACY
                effective|=parts[j][k]/256;
#else
                int z=acc[k]+c.charge[k];effective|=(z/256-(z-parts[j][k])/256);
#endif
            }
            for(auto v:e.elig)trace|=v;
            if(c.na){r.syn++;r.active+=!!effective;r.corr+=!!trace;}
            else {r.multi++;r.up+=!!effective;r.down+=!!trace;}
        }
    }
}
int main(){
    for(int cap:{64,256,1024}){
        Record all[8]={};
        #pragma omp parallel for num_threads(8)
        for(int l=0;l<8;l++){
            static thread_local Pool p;
            U rng=mix(3974+l);DNA g{};for(auto& x:g.x)x=int(roll(rng)%128)-64;
            germ(p,roll(rng));int bill=0;
            while(p.n<cap){int i=roll(rng)%p.n;divide_cell(p,p.z[i],i,bill,500000,g.x);}
            for(int t=0;t<96;t++){
                Sense f{};f.quantum=4;f.noise=roll(rng);
                for(int u=0;u<6;u++)for(int k=0;k<8;k++)f.x[u][k]=roll(rng)%750;
                if(t>=32)observe(p,all[l]);
                int de=int(roll(rng)%1101)-550;
                tick(p,g,f,de,500000,cap,Intact,bill);
            }
        }
        Record q{};for(auto r:all){q.syn+=r.syn;q.active+=r.active;q.corr+=r.corr;q.multi+=r.multi;q.up+=r.up;q.down+=r.down;}
        printf("%d,%lld,%lld,%lld,%lld,%lld,%lld\n",cap,(long long)q.syn,(long long)q.active,(long long)q.corr,(long long)q.multi,(long long)q.up,(long long)q.down);
#if !LEGACY
        assert(q.active>q.syn/20&&q.corr>q.syn/10&&q.up>q.multi/20&&q.down>q.multi/10);
#endif
    }
}
