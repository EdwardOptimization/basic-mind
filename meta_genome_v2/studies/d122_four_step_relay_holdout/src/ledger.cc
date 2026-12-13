// Independent financial and event auditor. Input is a transaction tape, no controller or terrain code.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <atomic>
namespace ledger {
using W=uint32_t;
static_assert(sizeof(W)==4&&sizeof(int)==4);
struct Item {W f[4];};
struct Raw {W f[30];};
inline int part(W a,int place){return int((a>>(8*place))%256);}
inline int signedhalf(W a){return int(a%32768)-int(a&32768);}
inline W stamp(W a){a=(a^(a>>16))*2146121005u;a=(a^(a>>15))*2221713035u;return a^(a>>16);}
#define REQUIRE(p) do{if(!(p))return __LINE__;}while(0)
int inspect(const Raw* e,int n,const int* stats,Item* dst,int& t){
    int energy=32768,death=0;
    W hash=123;
    int q[36]={};
    int size=0,awake=0;
    for(t=0;t<n;t++){
        const W* x=e[t].f;
        if(death){
            W check=0;
            for(int i=0;i<30;i++)check|=x[i];
            REQUIRE(!check);
            dst[t]={};continue;
        }
        REQUIRE(x[0]==W(t+1)&&x[5]==W(energy));
        int parents=part(x[6],0),active=part(x[6],1),fee=part(x[6],2);
        REQUIRE(fee==2*active+parents&&parents<32&&active<32);
        int load=x[19]%65536;
        REQUIRE(active==awake&&load==size);
        size=x[19]>>16;awake=x[28]>>24;
        REQUIRE(size<=464&&awake<=16);
        ++q[2];q[4]+=40;q[5]+=fee;q[21]+=active;q[22]+=load;
        energy-=40+fee;
        REQUIRE(W(energy)==x[7]);
        int actual=part(x[17],0),received=part(x[17],1),y=signedhalf(x[17]>>16);
        int flags=part(x[12],3),lead=part(x[12],0),next=part(x[12],1),decision=part(x[12],2);
        int think=flags%2,deny=flags>>1;
        int fresh=part(x[20],0),remove=part(x[20],1),wake=part(x[20],2),swap=part(x[20],3);
        int credit=part(x[23],0),sleep=part(x[23],1),fold=part(x[23],2),share=part(x[23],3);
        int sibling=part(x[28],0),correct=part(x[28],2),valid=part(x[28],1);
        int unpaid=(x[11]>>27)&1;
        REQUIRE((flags==0||flags==1||flags==3)&&lead<=5&&next<=5&&decision<=5);
        REQUIRE(decision==(deny?next:lead)&&y>=-512&&y<512&&received<=1);
        REQUIRE(!think||lead>0);
        REQUIRE(think||!x[13]);
        REQUIRE(fresh<2&&remove<2&&wake<2&&swap<2&&sleep<=2&&credit<=2&&fold<=2&&share<2&&sibling<2);
        REQUIRE(valid<2&&correct<=valid&&valid<=int(x[11]!=0));
        REQUIRE(credit||!(x[21]|x[22]|W(sleep)|W(fold)));
        if(energy<=0){
            death=1;
            REQUIRE(!(x[1]|x[2]|x[3]|x[4]|x[8]|x[9]|x[11]|x[12]|x[13]|x[14]|x[20]|x[23]));
        }else{
            energy-=6*think;
            if(energy<=0)death=2;
        }
        REQUIRE(W(energy)==x[15]);
        if(!death){
            int price=decision?80:24;
            REQUIRE(actual==1+decision);
            q[7]+=price;energy-=price;
            if(energy<=0)death=3;
        }else REQUIRE(!actual);
        REQUIRE(W(energy)==x[16]);
        if(!death){
            ++q[3];q[23]+=received;
            REQUIRE(received||!y);
            if(y>=0)q[8]+=y*64;else q[9]+=(-y)*64;
            q[10]+=y>=12;q[11]+=y<0;q[34]+=y<=-192;
            energy+=64*y;
            if(energy<=0)death=4;
        }else REQUIRE(!y&&!received);
        REQUIRE((!death&&received)||!credit);
        REQUIRE(int(x[6]>>24)==death&&W(energy)==x[18]);
        hash=stamp(hash+W(t)+W(actual)*65536+W(y)*59+W(energy)*101+W(death)*17);
        REQUIRE(x[29]==hash);
        q[6]+=6*think;q[12]+=think;q[13]+=deny;q[14]+=swap+sleep;q[15]+=wake;q[16]+=remove;
        q[17]+=fresh;q[18]+=x[11]!=0;q[19]+=unpaid;q[20]+=share;
        q[24]=std::max(size,q[24]);q[25]=std::max(awake,q[25]);
        q[29]+=sibling;q[30]+=valid;q[31]+=correct;q[32]+=fold;q[33]+=credit;
        W f0=W(actual)|(W(received)<<3)|((W(y)&1023)<<4)|(W(death)<<14)|(W(parents)<<17)|
             (W(active)<<22)|(W(flags)<<27)|(1u<<29);
        W f1=W(load)|(W(lead)<<10)|(W(next)<<13)|(W(decision)<<16)|(W(fresh)<<19)|(W(remove)<<20)|
             (W(wake)<<21)|(W(swap)<<22)|(W(sleep)<<23)|(W(fold)<<25)|(W(credit)<<27)|
             (W(share)<<29)|(W(sibling)<<30)|(W(x[11]!=0)<<31);
        W f3=W(size)|(W(awake)<<10)|(W(valid)<<15)|(W(correct)<<16)|(W(unpaid)<<17)|
             ((x[10]&63)<<18)|((x[11]&255)<<24);
        dst[t]={{f0,f1,x[13],f3}};
    }
    q[0]=energy;q[1]=energy>32768?energy-32768:0;
    q[26]=death;q[27]=energy>0;q[28]=int(hash);
    REQUIRE(bool(q[27])==!death&&(!death||q[1]==0));
    for(int j=0;j<36;j++)if(q[j]!=stats[j])return 1000+j;
    return 0;
}
#undef REQUIRE
extern "C" int validate(const Raw* tape,int m,int n,const int* stats,Item* compact){
    std::atomic<int> status{0};
    #pragma omp parallel for schedule(static)
    for(int i=0;i<m;i++){
        int t=0;
        int err=inspect(tape+size_t(i)*n,n,stats+36*i,compact+size_t(i)*n,t);
        if(err&&!status.exchange(err))std::fprintf(stderr,"tape violation row=%d step=%d check=%d\n",i,t,err);
    }
    return status.load();
}
}

