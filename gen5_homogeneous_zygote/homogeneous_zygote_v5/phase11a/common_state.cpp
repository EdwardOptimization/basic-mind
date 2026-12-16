// Descriptive engineering controls, separate from the preregistered trial.
// Frozen synthetic slices, not a new neural policy or fitness. Compare all
// four arithmetic reductions on the VERY SAME states, weights and presynaptic
// samples. Virtual charge remainders never feed back into the growing tissue.
#include "audit.hpp"
#include <cstdio>
#include <algorithm>
#include <omp.h>
#include <cstring>
using namespace tide;
struct Probe{L total,active[4],power[4],inward[4];};
void project(const Pool& p,int cidx,Probe& rec,I* shadow){
    const Cell& c=p.z[cidx];
    int raw[FAN][4]={},sum[4]={},gain[4]={},unit[FAN]={};
    for(int j=0;j<c.degree;j++){
        auto& e=c.in[j];auto& b=p.z[e.src];
        int q=0;for(auto w:e.weight)q+=ab(w);
        unit[j]=resistance(q/4);
        for(int k=0;k<4;k++){
            for(int h=0;h<4;h++)raw[j][k]+=e.weight[4*k+h]*b.s[h];
            sum[k]+=raw[j][k];gain[k]+=unit[j]*raw[j][k];
        }
    }
    for(int j=0;j<c.degree;j++){
        auto& b=p.z[c.in[j].src];if(b.na||b.no)continue;
        int on[4]={};
        rec.total++;
        for(int k=0;k<4;k++){
            int d=raw[j][k],q=sum[k],t=q+shadow[k],u=gain[k]+shadow[k+4];
            int hit[4]={d/256,q/256-(q-d)/256,t/256-(t-d)/256,u/256-(u-unit[j]*d)/256};
            for(int m=0;m<4;m++){on[m]|=hit[m];rec.power[m]+=ab(hit[m]);rec.inward[m]+=L(hit[m])*c.s[k];}
        }
        for(int m=0;m<4;m++)rec.active[m]+=!!on[m];
    }
    for(int k=0;k<4;k++){
        shadow[k]=(sum[k]+shadow[k])%256;
        shadow[k+4]=(gain[k]+shadow[k+4])%256;
    }
}
void permutation(){
    // A passive permutation of the species commutes with transport, optics,
    // extraction, and heat accounting. The sign table cannot affect vision.
    U r=6199;
    for(int run=0;run<12;run++){
        Lagoon a{};flood(a,{12420000+run,4,run,16,1+run%2},4);
        Lagoon b=a;int ix[6]={};for(int j=0;j<6;j++){int h=roll(r)%(j+1);ix[j]=j;std::swap(ix[h],ix[j]);}
        for(int j=0;j<6;j++)b.eps[ix[j]]=a.eps[j];
        for(int j=0;j<NV;j++)b.b[j].band=ix[a.b[j].band];
        Budget initial=inventory(a);
        for(int t=0;t<T;t++){
            V u[4];int fee[4]={};
            for(int i=0;i<4;i++)u[i]=limit({int(roll(r)%800)-400,int(roll(r)%800)-400},416);
            advance(a,u,fee);advance(b,u,fee);
            balance(a,initial);balance(b,initial);
            for(int j=0;j<NV;j++){
                assert(a.b[j].water==b.b[j].water);
                for(int k=0;k<6;k++)assert(a.b[j].m[k]==b.b[j].m[ix[k]]);
            }
            for(int i=0;i<4;i++){
                assert(!memcmp(a.a+i,b.a+i,sizeof(Animal)));
                Sense q,h;Patch z;see(a,i,z,q);see(b,i,z,h);
                for(int k=0;k<6;k++)assert(!memcmp(q.x[k],h.x[ix[k]],sizeof q.x[k]));
                for(int k=8;k<10;k++)assert(!memcmp(q.x[k],h.x[k],sizeof q.x[k]));
            }
        }
    }
}
int main(){
    permutation();
    puts("cap,projection,reduction,samples,changed,mean_L1,mean_dot");
    for(int cap:{64,256,1024}){
        Probe history[8][2]={};
        #pragma omp parallel for num_threads(8)
        for(int l=0;l<8;l++){
            static thread_local Pool p;
            U rng=mix(3974+l);DNA g{};for(auto& x:g.x)x=int(roll(rng)%128)-64;
            germ(p,roll(rng));int bill=0;
            while(p.n<cap){int i=roll(rng)%p.n;divide_cell(p,p.z[i],i,bill,500000,g.x);}
            I shadow[CAP][8]={};
            for(int t=0;t<96;t++){
                Sense f{};f.quantum=4;f.noise=roll(rng);
                for(int u=0;u<6;u++)for(int k=0;k<8;k++)f.x[u][k]=roll(rng)%750;
                Probe dummy{};
                for(int i=0;i<p.n;i++)project(p,i,t<32?dummy:history[l][!p.z[i].na],shadow[i]);
                tick(p,g,f,int(roll(rng)%1101)-550,500000,cap,Intact,bill);
            }
        }
        for(int t=0;t<2;t++)for(int m=0;m<4;m++){
            L n=0,a=0,x=0,y=0;
            for(auto& h:history){n+=h[t].total;a+=h[t].active[m];x+=h[t].power[m];y+=h[t].inward[m];}
            const char* key[]={"per_edge","sum_first","sum_with_remainder","plus_impedance"};
            printf("%d,%s,%s,%lld,%lld,%.9f,%.9f\n",cap,t?"internal":"return",key[m],
              (long long)n,(long long)a,double(x)/n,double(y)/n);
        }
    }
}
