#include "health.hpp"
#include <cmath>
#include <cstdio>
#include <set>
#include <cstring>
#include "kernels_check.hpp"
#ifdef NDEBUG
#error Assertions required
#endif
using namespace tide;
static_assert(CAP==1024 && LENGTH==80 && M_UNITS==1 && BUNDLES==8);
static_assert(sizeof(Edge)==130 && sizeof(pc_base::Pool)==sizeof(pcs_test::Pool));
static void fallback(){
    // Input fixture only. No candidates or held-out worlds are used.
    int ticks=0,peak=0;
    for(int q:{112,127}){
        auto a=std::make_unique<pc_base::Pool>();
        auto b=std::make_unique<pcs_test::Pool>();
        U r=birthkey(1280100000+(q-112),0);
        pc_base::DNA ga{};pcs_test::DNA gb{};
        for(auto &x:ga.x)x=int(roll(r)%256)-128;
        ga.x[11]=-96;ga.x[67]=q;
        std::memcpy(&gb,&ga,sizeof ga);
        pc_base::germ(*a,r);pcs_test::germ(*b,r);
        assert(std::memcmp(a.get(),b.get(),sizeof(*a))==0);
        for(int t=0;t<768;t++){
            Sense f{};f.noise=roll(r);f.quantum=4;
            for(auto &row:f.x)for(auto &v:row)v=int(roll(r)%1451);
            int ca=0,cb=0,de=int(roll(r)%4097)-2048,stock=BIRTH+int(roll(r)%16000);
            Motor ma=pc_base::tick(*a,ga,f,de,stock,16,pc_base::Intact,ca);
            Motor mb=pcs_test::tick(*b,gb,f,de,stock,16,pcs_test::Intact,cb);
            assert(ca==cb && !std::memcmp(&ma,&mb,sizeof ma));
            assert(!std::memcmp(a.get(),b.get(),sizeof(*a)));
            peak=hi(peak,a->n);ticks++;
        }
    }
    assert(peak>1&&ticks==1536);
    std::printf(R"({"fallback_ticks":%d,"fallback_g11":-96,"fallback_g67":[112,127],"pool_bytes":%zu,"fallback_peak":%d,"edge_bytes":%zu,"pool_motor_bill_differences":0,)",ticks,sizeof(pc_base::Pool),peak,sizeof(Edge));
}
int main(){
    fallback();
    auto owner=std::make_unique<Pool>();
    auto& p=*owner;
    std::set<U> keys;
    double sum=0,ss=0;
    for(int a=0;a<1024;a++){
        int salt=1280100000+a;
        assert(salt>=1276000000&&salt<=1280999999);
        U key=birthkey(salt,0);assert(keys.insert(key).second);
        germ(p,key);auto& c=p.z[0];
        assert(p.n==1 && !c.degree && c.na==4 && c.no==4);
        L mounted=0,reachable=0;wiring_health(p,mounted,reachable);
        assert(mounted==1&&reachable==1);
        U r=mix(key);for(int k=0;k<5;k++)roll(r);
        assert(r==p.rng && c.oscillator==mix(key^1737));
        U q=mix(c.oscillator^0x9e3779b9u);int perm[4]={};
        for(int k=0;k<4;k++){int v=roll(q)%U(k+1);perm[k]=perm[v];perm[v]=k;}
        U tex=mix(q);int side=(1+int(tex%4))*(tex&16?-1:1);
        int dot0=0,norm1=0,norm2=0;
        for(int i=0;i<4;i++){
            int row=0,col=0;
            for(int j=0;j<4;j++){
                int target=dot(cardinal(i),cardinal(c.quad[j]))/4096;
                int w=c.out.weight[4*i+j];
                assert(c.aff.weight[4*j+i]==target);
                row+=w;col+=c.out.weight[4*j+i];
                if(UNALIGNED){
                    int d=(4+perm[i]-c.quad[j])&3;
                    assert(w==(d&1?side:10+int(tex%5))*(d>1?-1:1));
                    assert((ab(w)>=10&&ab(w)<=14)||(ab(w)>=1&&ab(w)<=4));
                }else{assert(w==target && ((w==16)==(i==c.quad[j])));}
                dot0+=w*target;norm1+=w*w;norm2+=target*target;
            }
            assert(!row&&!col);
        }
        double cosine=dot0/std::sqrt(double(norm1)*norm2);
        sum+=cosine;ss+=cosine*cosine;
        if(!UNALIGNED)assert(cosine==1);
        int bill=0;Cell blank{};p.muscular=0;p.sensory=255;
        for(int j=0;j<4;j++)blank.quad[j]=c.quad[j];
        blank.oscillator=c.oscillator;
        attach(p,blank,bill,BIRTH);
        assert(!blank.na && blank.no==4);
    }
    assert(!UNALIGNED||std::abs(sum/1024)<0.08);
    germ(p,birthkey(1280100000,0));p.n=3;
    p.z[1]=Cell{};p.z[2]=Cell{};
    p.z[0].degree=1;p.z[0].in[0].src=1;
    p.z[1].degree=1;p.z[1].in[0].src=2;
    int extra=(slot(p.z[0].aff.src)+1)%8;
    p.z[2].na=4;p.z[2].aff.src=aperture(extra);p.sensory|=1u<<extra;
    L m=0,h=0;wiring_health(p,m,h);assert(m==2&&h==2);
    p.z[1].degree=0;wiring_health(p,m,h);assert(m==2&&h==1);
    std::printf("\"birthkeys\":1024,\"min_seed\":1280100000,\"max_seed\":1280101023,\"zero_hop\":1024,\"bipolar\":1024,\"no_rng_shift\":1024,\"aligned\":%s,\"cosine\":%.15g,\"cosine_rms\":%.15g,\"reach_graph\":true}\n",UNALIGNED?"false":"true",sum/1024,std::sqrt(ss/1024));
}
