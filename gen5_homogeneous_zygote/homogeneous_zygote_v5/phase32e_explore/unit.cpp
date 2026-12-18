#include "observed_trial.hpp"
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
        U r=birthkey(592100000+(q-112),0);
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
static_assert(sizeof(pcsg_test::Pool)==sizeof(pcs_test::Pool));
static_assert(sizeof(pcsg_test::Pool)==sizeof(pcsg_reference::Pool));
static_assert(sizeof(pcsg_test::Edge)==130 && sizeof(pcsg_test::DNA)==80);
static int trajectory(int value){
    auto a=std::make_unique<pcsg_test::Pool>();
    auto b=std::make_unique<pcs_test::Pool>();
    auto reference=std::make_unique<pcsg_reference::Pool>();
    pcsg_test::DNA ga{};
    pcs_test::DNA gb{};
    pcsg_reference::DNA gr{};
    U r=birthkey(592100000+256+value,0);
    for(auto &x:ga.x)x=int(roll(r)%256)-128;
    ga.x[12]=value;
    std::memcpy(&gb,&ga,sizeof ga);
    std::memcpy(&gr,&ga,sizeof ga);
    pcsg_test::germ(*a,r);
    if(value<=0)pcs_test::germ(*b,r);
    else pcsg_reference::germ(*reference,r);
    int high=0,edges_seen=0;
    for(int t=0;t<768;t++){
        Sense f{};f.noise=roll(r);f.quantum=4;
        for(auto &row:f.x)for(auto &v:row)v=int(roll(r)%1451);
        int ca=0,cb=0,de=int(roll(r)%4097)-2048,stock=BIRTH+int(roll(r)%16000);
        Motor ma=pcsg_test::tick(*a,ga,f,de,stock,PACKAGE_EVO_CAP,pcsg_test::Intact,ca);
        Motor mb;
        if(value<=0){
            mb=pcs_test::tick(*b,gb,f,de,stock,PACKAGE_EVO_CAP,pcs_test::Intact,cb);
            assert(!std::memcmp(a.get(),b.get(),sizeof(*a)));
        }else{
            mb=pcsg_reference::tick(*reference,gr,f,de,stock,PACKAGE_EVO_CAP,pcsg_reference::Intact,cb);
            assert(!std::memcmp(a.get(),reference.get(),sizeof(*a)));
        }
        assert(ca==cb && !std::memcmp(&ma,&mb,sizeof ma));
        high=hi(high,a->n);edges_seen+=a->bonded-a->pruned;
    }
    assert(high>1 && edges_seen>0);return high;
}
static void extreme(int sign){
    auto p=std::make_unique<pcsg_test::Pool>();
    p->n=17;
    auto& dst=p->z[0];dst.degree=16;
    pcsg_test::DNA g{};g.x[12]=127;
    const int num=32+2*pos(int(g.x[12]));
    assert(num==286);
    int x[4],r[4],z[4]={},ac[4]={},single=0,total_conduct=0;
    for(int j=0;j<16;j++){
        auto& e=dst.in[j];e.src=I(j+1);
        auto& src=p->z[j+1];
        int conduct=0;
        for(auto& v:e.weight){v=352;conduct+=ab(v);}
        assert(conduct/4==1408);total_conduct+=conduct/4;
        for(int k=0;k<4;k++){
            src.s[k]=x[k]=sign*2048;
            src.ac[k]=r[k]=sign*624;
        }
        pcsg_test::contacts(e,x,r,dst.s,z,ac,g.x,0,132,pcsg_test::Fixed,1);
        if(j==0)single=z[0];
    }
    int den=48+total_conduct;
    assert(total_conduct==22528 && den==22576);
    Sense f{};I next[4]={};
    pcsg_test::integrate(dst,g.x,*p,f,0,pcsg_test::Fixed,next,0,0,nullptr);
    for(int k=0;k<4;k++){
        assert(z[k]==sign*46137344 && z[k]-single==sign*43253760);
        assert(L(z[k])*num==L(sign)*13195280384LL);
        int with_j=int(L(z[k])*num/den),without_j=int(L(z[k]-single)*num/den);
        int axial=int(L(ac[k])*num/den);I a=0,b=0,c=0;
        assert(with_j==sign*584482 && without_j==sign*547952 && axial==sign*178084);
        assert(pcsg_test::reduce_current(with_j,a)==sign*2283 && a==sign*34);
        assert(pcsg_test::reduce_current(without_j,b)==sign*2140 && b==sign*112);
        assert(pcsg_test::reduce_current(axial,c)==sign*695 && c==sign*164);
        assert(dst.charge[k]==a && dst.axial[k]==c && dst.ac[k]==sign*624);
    }
    // Exercise the actual sampler. Below one LSB at 32, above it at 286.
    auto probe=std::make_unique<Pool>();probe->n=2;
    auto& tgt=probe->z[0];tgt.degree=1;tgt.in[0].src=1;tgt.in[0].weight[0]=1;
    probe->z[1].s[0]=64*sign;
    DNA dna{};dna.x[12]=127;L stats[columns]={};
    sample(*probe,dna,stats,Intact);
    assert(stats[iback]==1 && stats[iconduct]==PCSG);
    L off[columns]={};sample(*probe,dna,off,Silent);
    assert(off[iback]==1 && off[iconduct]==0);
}
static_assert(sizeof(pcsgd_test::Pool)==sizeof(pcsg_test::Pool));
static_assert(sizeof(load_oracle::Pool)==sizeof(pcsg_test::Pool));
static_assert(sizeof(pcsgd_test::Edge)==130 && sizeof(pcsgd_test::DNA)==80);
struct Track {int peak,bonds;};
static Track burden_trajectory(int value){
    auto a=std::make_unique<pcsgd_test::Pool>();
    auto b=std::make_unique<pcsg_test::Pool>();
    auto ref=std::make_unique<load_oracle::Pool>();
    U r=birthkey(592100000+704+value,0);
    pcsgd_test::DNA ga{};
    pcsg_test::DNA gb{};
    load_oracle::DNA gr{};
    for(auto &x:ga.x)x=int(roll(r)%256)-128;
    ga.x[13]=value;
    std::memcpy(&gb,&ga,sizeof ga);std::memcpy(&gr,&ga,sizeof ga);
    pcsgd_test::germ(*a,r);
    if(value<=0)pcsg_test::germ(*b,r);
    else load_oracle::germ(*ref,r);
    int peak_n=0;
    for(int t=0;t<768;t++){
        Sense f{};f.noise=roll(r);f.quantum=4;
        for(auto& row:f.x)for(auto& v:row)v=int(roll(r)%1451);
        int ca=0,cb=0,de=int(roll(r)%4097)-2048,stock=BIRTH+int(roll(r)%16000);
        Motor ma=pcsgd_test::tick(*a,ga,f,de,stock,64,pcsgd_test::Intact,ca);
        Motor mb;
        if(value<=0){
            mb=pcsg_test::tick(*b,gb,f,de,stock,64,pcsg_test::Intact,cb);
            assert(!std::memcmp(a.get(),b.get(),sizeof(*a)));
        }else{
            mb=load_oracle::tick(*ref,gr,f,de,stock,64,load_oracle::Intact,cb);
            assert(!std::memcmp(a.get(),ref.get(),sizeof(*a)));
        }
        assert(!std::memcmp(&ca,&cb,sizeof ca) && !std::memcmp(&ma,&mb,sizeof ma));
        peak_n=hi(peak_n,a->n);
    }
    assert(peak_n>1 && a->bonded>0);
    return {peak_n,a->bonded};
}
static void load_limits(){
    auto a=std::make_unique<pcsgd_test::Pool>();
    auto load=[&](int n){
        a->n=n;a->created=n==1?0:28;a->bonded=n*lo(n-1,16);a->frac=2047;
        assert(pcsgd_test::peripheral(*a)<=36);
        return pcsgd_test::upkeep(*a)-a->frac;
    };
    auto pressure=[](int h,int g){return int(L(h)*L(pos(g))/2048);};
    const int large=load(1024),small=load(16),birth=load(1);
    assert(large==66596 && L(large)*127<2147483647LL);
    assert(pressure(large,127)==4129 && L(large)*127%2048==1500);
    assert(small==1012 && pressure(small,127)==62 && L(small)*127%2048==1548);
    assert(!pressure(small,1)&&!pressure(small,2));
    assert(!pressure(682,3)&&pressure(683,3)==1);
    assert(birth==9);
    for(int g=-128;g<=127;g++)assert(!pressure(birth,g));
    assert(!pressure(16,127)&&pressure(17,127)==1);
    assert(!pressure(2047,1)&&pressure(2048,1)==1);
    for(int raw_drive:{-4129,-1,0})for(int fuel:{0,1,256,1024}){
        assert(!pos(raw_drive) && !((lo(92,pos(raw_drive))*fuel)/256));
    }
    Track x=burden_trajectory(-128),y=burden_trajectory(-1),z=burden_trajectory(0);
    assert(load_oracle::events==0);
    Track ref=burden_trajectory(127);assert(load_oracle::events>0);
    std::printf(R"("pcsgd_fallback_ticks":2304,"pcsgd_fallback_g13":[-128,-1,0],"pcsgd_fallback_peaks":[%d,%d,%d],"pcsgd_fallback_bonds":[%d,%d,%d],"pcsgd_oracle_ticks":768,"pcsgd_oracle_g13":127,"pcsgd_oracle_cap":64,"pcsgd_oracle_peak":%d,"pcsgd_oracle_nonzero_burden":%lld,"pcsgd_pool_motor_bill_differences":0,"H16":[1012,62,1548],"H1024":[66596,4129,1500],"load_boundaries":"PASS","H_min":9,"H_first_nonzero_g13_1_3_127":[2048,683,17],)",x.peak,y.peak,z.peak,x.bonds,y.bonds,z.bonds,ref.peak,load_oracle::events);
}
int main(){
    fallback();load_limits();
    int fallback_peak=0;
    for(int v:{-128,-1,0})fallback_peak=hi(fallback_peak,trajectory(v));
    int ref_peak=trajectory(127);
    extreme(1);extreme(-1);
    std::printf(R"("pcsg_fallback_ticks":2304,"pcsg_fallback_g12":[-128,-1,0],"pcsg_fallback_peak":%d,"oracle_ticks":768,"oracle_g12":127,"oracle_peak":%d,"oracle":"unsigned 128-bit magnitude, independent signed remainder","pcsg_pool_motor_bill_differences":0,"extreme_signs":[1,-1],"extreme_rec_num":286,"conduct_sum":22528,"denominator":22576,"positive_with":[584482,2283,34],"positive_without":[547952,2140,112],"positive_axial":[178084,695,164,624],"sample_127_count":%d,)",fallback_peak,ref_peak,PCSG);
    auto owner=std::make_unique<Pool>();
    auto& p=*owner;
    std::set<U> keys;
    double sum=0,ss=0;
    for(int a=0;a<1024;a++){
        int salt=592100000+a;
        assert(salt>=588000000&&salt<=592999999);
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
    germ(p,birthkey(592100000,0));p.n=3;
    p.z[1]=Cell{};p.z[2]=Cell{};
    p.z[0].degree=1;p.z[0].in[0].src=1;
    p.z[1].degree=1;p.z[1].in[0].src=2;
    int extra=(slot(p.z[0].aff.src)+1)%8;
    p.z[2].na=4;p.z[2].aff.src=aperture(extra);p.sensory|=1u<<extra;
    L m=0,h=0;wiring_health(p,m,h);assert(m==2&&h==2);
    p.z[1].degree=0;wiring_health(p,m,h);assert(m==2&&h==1);
    std::printf("\"birthkeys\":1024,\"min_seed\":592100000,\"max_seed\":592101023,\"zero_hop\":1024,\"bipolar\":1024,\"no_rng_shift\":1024,\"aligned\":%s,\"cosine\":%.15g,\"cosine_rms\":%.15g,\"reach_graph\":true}\n",UNALIGNED?"false":"true",sum/1024,std::sqrt(ss/1024));
}
