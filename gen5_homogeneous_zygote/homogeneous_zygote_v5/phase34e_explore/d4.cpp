#include "audit.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <memory>
#include <initializer_list>
using namespace tide;
V rot(V a,int g){
    if(g&4)a.x=-a.x;
    for(int k=0;k<(g&3);k++)a={-a.y,a.x};
    return a;
}
int dir(int i,int g){return ((g&4?2-i:i)+(g&3))&3;}
bool same(V a,V b){return a.x==b.x&&a.y==b.y;}
Lagoon transform(const Lagoon& s,int g){
    Lagoon t=s;
    for(int j=0;j<NV;j++){
        int k=transform_index(j,g);auto& b=t.b[k];
        b=s.b[j];b.flux=rot(b.flux,g);b.rx=b.ry=b.ox=b.oy=0;
        for(int l=0;l<4;l++){
            if(dir(l,g)==0)b.rx=pore(s,j,l);
            if(dir(l,g)==1)b.ry=pore(s,j,l);
        }
    }
    V origin=centre(s,24);
    for(int i=0;i<s.n;i++){
        auto& a=t.a[i];a.p=origin+rot(a.p-origin,g);a.force=rot(a.force,g);a.v=rot(a.v,g);
        int chart=a.eye,angle=(g&3)*16384+((g&4)?32768-chart:chart);
        a.eye=a.limb=(angle&65535)|((chart&65536)^((g&4)<<14));
    }
    return t;
}
void equivariance(){
    U r=768100000u;
    for(int g=0;g<8;g++){
        Lagoon s{};flood(s,{768000000,4,680230340,16,1},4);
        auto t=transform(s,g);Budget x=inventory(s);
        for(int h=0;h<T;h++){
            V a[4],b[4];int fees[4]={};
            for(int i=0;i<4;i++){
                a[i]=limit(V{int(roll(r)%769)-384,int(roll(r)%769)-384},416);b[i]=rot(a[i],g);
                assert(same(rot(rotate(a[i],s.a[i].limb),g),rotate(a[i],t.a[i].limb)));
            }
            advance(s,a,fees);advance(t,b,fees);balance(t,x);balance(s,x);
            for(int j=0;j<NV;j++){
                auto& u=s.b[j];auto& w=t.b[transform_index(j,g)];
                assert(w.store==u.store);assert(w.water==u.water&&same(rot(u.flux,g),w.flux));
                for(int l=0;l<S;l++)assert(u.m[l]==w.m[l]&&u.c[l]==w.c[l]);
            }
            for(int i=0;i<4;i++){
                auto& u=s.a[i];auto& v=t.a[i];V o=centre(s,24);
                assert(u.e==v.e&&same(rot(u.p-o,g),v.p-o)&&same(rot(u.v,g),v.v)&&same(rot(u.force,g),v.force));
                for(auto* a:{&u,&v}){
                    assert(a->absorbed==a->income+a->loss);
                    assert(a->e==pos(BIRTH+a->income-a->loss-BASE*a->aliveTicks-a->motor-a->rent-a->hurt));
                }
                Sense f,h2;Patch l;see(s,i,l,f);see(t,i,l,h2);
                for(int k=0;k<D;k++)for(int d=0;d<8;d++)
                    assert(f.x[k][d]==h2.x[k][((g&4?4-d:d)+2*g)&7]);
                Transit ta{},tb{};Animal p=u,q=v;p.ds=q.ds=0;
                afferent(ta,f,p,0);afferent(tb,h2,q,0);
                assert(!memcmp(&f,&h2,sizeof f));
            }
        }
    }

}
int main(){
    equivariance();
    int dry=0;
#if WORLD_ID == 18
    for(int i=0;i<1024;i++)dry+=pos(period(i+44,12000)-3600)==0;
    assert(dry==595);
#elif WORLD_ID == 34
    int single=0,blank=0,overlap=0,positive=0,max_c=0;
    int low=256,high=0;
    for(int f=0;f<1024;++f){
        int gates=0,enabled=0;
        for(int k=0;k<6;++k){
            int shift=((k/2)+3*(k%2))*1024/6;
            int tq=(f+1024-shift)%1024;
            int c=tq<144 ? tq*(144-tq)*7/2 : 0;
            gates+=tq<144;enabled+=c>0;max_c=std::max(max_c,c);
            for(int j=0;j<3;++j){
                int active=0;
                for(int t=256*j;t<256*(j+1);++t){
                    int phase=(f+4*t+1024-shift)%1024;
                    active+=phase>0&&phase<144;
                }
                assert(active==35||active==36);low=std::min(low,active);high=std::max(high,active);
            }
        }
        single+=gates==1;blank+=!gates;overlap+=gates>1;positive+=enabled>0;
    }
    assert(single==864&&blank==160&&overlap==0&&positive==858&&max_c==18144);
    assert(low==35&&high==36&&((35000*144+11000*880)*6/1024+4*7000)==114250);
    dry=1024-positive;
#else
#error Unsupported world
#endif
    Lagoon a{};
    flood(a,{768000000,4,680230340,16,1},4);
    for(int m=0;m<3;m++)assert(a.eps[2*m]==-a.eps[2*m+1]);
    int swaps=0,checked=0,different=0,clipped=0;
    U r=768100000u;
    for(int test=0;test<12;test++){
        // Nonzero, unequal concentrations, including sums above the cap.
        for(auto& b:a.b)for(int i=0;i<S;i++){
            int desired=1+int(roll(r)%(test<6?900u:26500u));
            b.m[i]=int((L(b.water)*desired+1023)/1024);
            b.c[i]=density(b.m[i],b.water);
            assert(b.c[i]>0);
        }
        for(auto& b:a.b)for(int m=0;m<3;m++)
            clipped+=b.c[2*m]+b.c[2*m+1]>32000;
        a.photons=roll(r);
        for(int mask=1;mask<8;mask++){
            Lagoon b=a;
            for(auto& h:b.b)for(int m=0;m<3;m++)if(mask&(1<<m)){
                std::swap(h.m[2*m],h.m[2*m+1]);
                std::swap(h.c[2*m],h.c[2*m+1]);
            }
            for(int id=0;id<4;id++){
                Patch patch{};Sense f{},g{};
                see(a,id,patch,f);see(b,id,patch,g);
                for(int k=0;k<S;k++)for(int l=0;l<8;l++){
                    assert(f.x[k][l]>0 && f.x[k][l]==g.x[k][l]);
                    assert(f.x[k][l]==f.x[(k+3)%6][l]);
                }
                ++swaps;
                if(mask!=1)continue;
                for(int k=0;k<3;k++)for(int h=0;h<K;h++){
                    int i=k*K+h,j=i+3*K,dir=h/16,d=h&7;
                    U u=f.noise+U(i)*0x9e3779b9u,v=f.noise+U(j)*0x9e3779b9u;
                    assert(u!=v);
                    int intensity=bound(((8-d)*f.x[k][2*dir]+d*f.x[k][2*dir+1])/8,1536);
                    int x=channel(f,i,nullptr),y=channel(f,j,nullptr);
                    assert(x==sample_flux(intensity,u,f.quantum)&&y==sample_flux(intensity,v,f.quantum));
                    different+=(x!=y);++checked;
                }
            }
        }
    }
    assert(swaps==12*7*4 && checked==12*4*3*K && different>0 && clipped>0);
    printf("{");
#if WORLD_ID == 34
    printf(R"("single":%d,"all_closed":%d,"overlap":%d,"c_positive":%d,"peak_c":%d,"per_cycle_min":%d,"per_cycle_max":%d,"nominal_head":11425,)",single,blank,overlap,positive,max_c,low,high);
#endif
    printf(R"("zero_c_phases":%d,)",dry);
    printf(R"("D4":8,"seed":768000000,"ticks_per_transform":768,"frames":24576,"energy":0,"water":0,"solutes":[0,0,0,0,0,0],"nonzero_states":12,"swapped_fields":%d,"clipped_pairs":%d,"distinct_channel_keys":%d,"unequal_samples":%d,"ideal_pair_mismatches":0,"ideal_swap_mismatches":0})",swaps,clipped,checked,different);
    puts("");
}
