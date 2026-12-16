#include <initializer_list>
// Post-lock instrumentation on disjoint development addresses only.
// None of these quantities is visible to a cell or the selector.
#include "match.hpp"
#include <cstdio>
#include <cassert>
#include <cstring>
#include <omp.h>
using namespace tide;
struct Probe{
    L lives,live,cell_ticks,peripheral,internal,energy,uptake,motor,micro_work,damage,stock,
      internal_edges,nonzero,any_elig,any_rem,weighted_exit,contact_updates,chemical,
      nonzero_s,nonzero_ac,excited,tries,ca_change,gap_changes,actuations,
      divergence_noValue,divergence_silent,divergence_dark,Ndark,aliveDark,N64,Nend;
};
struct Replicate{
    Lagoon s;Transit pipe;Patch patch;
    Pool p;
    void begin(int id,int mode){
        flood(s,{id,mode,id^0x63824,0,1},1);germ(p,birthkey(id^0x63824,0));
        pipe={};patch={};
    }
    V command(const DNA& g,int t,int cap,int cut,bool dark,int& cost){
        Animal& a=s.a[0];
        if(!a.e)return {};
        Sense f;see(s,0,patch,f);
        // Remove only constant scattered background and the two geometric
        // channels in the empty desert. Leave slip/impact, body and water live.
        if(dark)for(int k=0;k<8;k++)f.x[0][k]=f.x[1][k]=f.x[2][k]=f.x[3][k]=f.x[4][k]=f.x[5][k]=0;
        return efferent(pipe,thrust(tick(p,g,afferent(pipe,f,a,t),a.flow,a.e,cap,cut,cost)),a,t);
    }
};
static void visit(const DNA& g,int id,int env,int cap,Probe& o){
    static thread_local Replicate b[4];
    for(auto& m:b)m.begin(id,env);
    int different[4]={};
    auto& r=b[0];auto& p=r.p;auto& a=r.s.a[0];o.lives++;
    for(int t=0;t<T;t++){
        if(a.e){
            o.live++;o.cell_ticks+=p.n;
            // Exact incoming chemical sub-LSB terms. The electrical loop
            // reads the pre-tick eligibility before writing its new value.
            for(int j=0;j<p.n;j++){
                const Cell& c=p.z[j];
                int net=bound(a.flow+c.synthesis-c.flow_ema/32,2048);
                int chem=bound(net+net*ab(net)/128,1536)*(128+g.x[15]);
                o.chemical+=chem!=0;
                for(int k=0;k<c.degree;k++){
                    auto& e=c.in[k];
                    if(c.na&&p.z[e.src].na)continue;
                    for(I value:e.elig)o.contact_updates+=int(value)*chem/65536!=0;
                }
            }
            if(t==63)o.N64+=p.n;
            if(t%16==0){
                // Paired two-hop interventions applied to duplicate calcium
                // fields without advancing, overwriting or reusing the subject.
                static thread_local Pool q,z;
                z.n=q.n=p.n;
                for(int i=0;i<p.n;i++){
                    auto& c=p.z[i];auto& l=q.z[i];auto& m=z.z[i];
                    l.ca_max=m.ca_max=c.ca_max;l.na=m.na=c.na;l.no=m.no=c.no;
                    l.degree=m.degree=c.degree;
                    for(int j=0;j<c.degree;j++)l.in[j].src=m.in[j].src=c.in[j].src;
                }
                exchange(q,Intact);exchange(z,Silent);
                for(int i=0;i<p.n;i++){
                    o.tries++;
                    o.ca_change+=q.z[i].last_ca!=z.z[i].last_ca;
                    o.gap_changes+=p.z[i].na&&q.z[i].last_ca!=z.z[i].last_ca;
                }
            }
        }
        V ref{};
        for(int i=0;i<(env?3:4);i++){
            auto& m=b[i];int cost=0;
            if(i==3&&m.s.a[0].e)o.Ndark+=m.p.n;
            V u=m.command(g,t,cap,i==1?NoValue:i==2?Silent:Intact,i==3,cost);
            if(!i)ref=u;
            if(norm2(u-ref))different[i]=1;
            if(!i&&a.e){
                o.actuations+=norm2(u)>0;
                for(int j=0;j<p.n;j++){
                    Cell& c=p.z[j];
                    int hid=!c.na&&!c.no;o.internal+=hid;o.peripheral+=!hid;
                    if(hid){
                        int active=0,ac=0;
                        for(int l=0;l<4;l++){active+=c.s[l]!=0;ac+=c.ac[l]!=0;}
                        o.nonzero_s+=active>0;o.nonzero_ac+=ac>0;o.excited+=c.last_ca>0;
                    }
                    for(int k=0;k<c.degree;k++){
                        auto& e=c.in[k];auto& src=p.z[e.src];
                        if(!hid&&src.na)continue;
                        o.internal_edges++;int w=0,rem=0,elig=0;
                        for(int l=0;l<16;l++){
                            w+=e.weight[l]!=0;elig+=e.elig[l]!=0;rem+=e.rem[l]!=0;
                        }
                        o.nonzero+=w>0;o.any_elig+=elig>0;o.any_rem+=rem>0;
                        o.weighted_exit+=!src.na&&c.na&&w>0;
                    }
                }
            }
            V v=a.v;int j=boxof(a.p);
            advance(m.s,&u,&cost);
            if(!i&&a.e){
                V w=velocity(r.s.b[j]),drift=w+scale(v-w,256-a.drag,256);
                V next=limit(drift+scale(u,1,a.mass),114);
                o.micro_work+=L(pos(norm2(next-w)-norm2(drift-w)))*a.mass*1000000/15500+L(norm2(next-drift))*1000000/110;
            }
        }
    }
    o.energy+=pos(a.e-BIRTH);o.motor+=a.motor;o.damage+=a.hurt;o.stock+=a.e;o.uptake+=a.soft;
    o.divergence_noValue+=different[1];o.divergence_silent+=different[2];o.divergence_dark+=different[3];
    o.aliveDark+=b[3].s.a[0].e>0;o.Nend+=p.n;
}
int main(int argc,char**argv){
    assert(argc==3);DNA g[2];
    for(int i=0;i<2;i++){auto f=fopen(argv[1+i],"rb");assert(f&&fread(g+i,1,sizeof(DNA),f)==80);fclose(f);}
    // Check the right/upper wall against the actual small span.
    Scene s{};s.span=6400;
    Animal a{};a.e=BIRTH;a.p={6390,6388};a.v={50,52};solids(s,a);
    assert(a.p.x==6400-RAD-1&&a.p.y==6400-RAD-1);
    constexpr int count=16;
    puts("dna,env,cap,lives,live,cell_ticks,peripheral,internal,energy,uptake,motor,micro_work,damage,stock,internal_edges,nonzero,any_elig,any_rem,weighted_exit,contact_updates,chemical,nonzero_s,nonzero_ac,excited,tries,ca_change,gap_changes,actuations,divergence_noValue,divergence_silent,divergence_dark,Ndark,aliveDark,N64,Nend");
    for(int arm=0;arm<2;arm++)for(int env:{0,3,4})for(int cap:{16,1024}){
        Probe o[count]={};
        #pragma omp parallel for num_threads(16)
        for(int i=0;i<count;i++)visit(g[arm],1981000000+env*10000+i,env,cap,o[i]);
        printf("%d,%d,%d",arm,env,cap);
        L row[sizeof(Probe)/sizeof(L)]={};
        for(auto& item:o){
            L a[sizeof(Probe)/sizeof(L)];memcpy(a,&item,sizeof a);
            for(unsigned j=0;j<sizeof(Probe)/sizeof(L);j++)row[j]+=a[j];
        }
        for(auto v:row)printf(",%lld",(long long)v);
        puts("");
    }
}
