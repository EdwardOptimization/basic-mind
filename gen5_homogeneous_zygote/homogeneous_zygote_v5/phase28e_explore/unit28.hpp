#pragma once
#include <algorithm>
#include <cstring>
#include <limits>
#ifdef NDEBUG
#error assertions must be active
#endif
#if INHIBITION
namespace tide {
#include "original_uptake.inc"
}
static_assert(std::numeric_limits<int>::max() > 768*1850+32000*6+3100);
static void same_pool_ledger(const tide::Lagoon& a,const tide::Lagoon& b){
    assert(!std::memcmp(a.b,b.b,sizeof a.b));
    assert(!std::memcmp(a.extracted,b.extracted,sizeof a.extracted));
}
static void same_balance(const tide::Animal& a,const tide::Animal& b){
    assert(a.e==b.e&&a.income==b.income&&a.loss==b.loss&&a.absorbed==b.absorbed);
}
static void check_uptake(){
    using namespace tide;
    int perms=0,equiv=0,blind=0,clear=0,low_stock=0,heterogeneous=0;
    for(int w=0;w<16;w++){
        int seed=1211000000+w;
        Spec spec{seed,4,seed^0x54dbdc4,16,1};
        Lagoon s{};
        // Reusing a nonempty object must also clear every unoccupied slot.
        for(int n:{1,4}){
            for(int l=0;l<4;l++){
                s.multi_pos_ticks[l]=999;
                for(int k=0;k<S;k++)s.sat[l][k]=1111;
            }
            flood(s,spec,n);
            for(int l=0;l<4;l++){
                assert(!s.multi_pos_ticks[l]);
                for(int k=0;k<S;k++)assert(!s.sat[l][k]);
            }
        }
        U r=mix(U(seed));int j=boxof(s,s.a[0].p);
        auto& pool=s.b[j];
        for(int k=0;k<S;k++){
            pool.m[k]=w==1?int(roll(r)%61):1+int(roll(r)%220000);
            if(w==2)pool.m[k]=(s.eps[k]<0?320000:200);
            if(w==3)pool.m[k]=(s.eps[k]>0?320000:500);
            pool.c[k]=density(pool.m[k],pool.water);
        }
        // Force a share-limited case and sub-unit integer remainders.
        if(w==0){
            pool.water=40;
            for(int k=0;k<S;k++){
                pool.m[k]=3*k+2;pool.c[k]=density(pool.m[k],pool.water);
            }
        }
        ledger13(s,true);
        for(int l=0;l<4;l++){
            auto& a=s.a[l];a.p=centre(s,j);
            a.e=(w%3==2?l+1:BIRTH);a.contacts=0;
            for(int k=0;k<S;k++)s.sat[l][k]=int(roll(r)%49);
        }
        Lagoon old=s,z=s;
        w18_uptake(old);uptake(z);
        ledger13(old,false);ledger13(z,false);
        same_pool_ledger(old,z);
        for(int l=0;l<4;l++){
            same_balance(old.a[l],z.a[l]);
            int sum=0;
            for(int k=0;k<S;k++){
                assert(z.sat[l][k]*4==z.extracted[k]);sum+=z.sat[l][k];
            }
            assert(sum==z.a[l].absorbed);
        }
        ++equiv;
        for(int l=0;l<4;l++)for(int k=0;k<S;k++)
            s.sat[l][k]=int(roll(r)%12500)+15000*l;
        Lagoon ref=s;
        uptake(ref);ledger13(ref,false);
        int total=0;
        for(int k=0;k<S;k++)total+=pool.c[k];
        for(int l=0;l<4;l++){
            int gain=0,cost=0,positive=0;
            for(int k=0;k<S;k++){
                int prev=pos(s.sat[l][k]-48);
                int raw=int((int64_t(pool.c[k])*s.umax)/(prev+total+s.km));
                int x=std::min(raw,pool.m[k]/4);
                low_stock+=raw>x;
                assert(ref.sat[l][k]-x==prev);
                if(s.eps[k]>0){gain+=x;positive+=(x>0);}else cost+=x;
            }
            const auto& a=ref.a[l];
            assert(a.e==pos(s.a[l].e+gain-cost)&&a.income==gain&&a.loss==cost);
            assert(a.absorbed==gain+cost&&ref.multi_pos_ticks[l]==(positive>=2));
            heterogeneous+=(a.absorbed!=ref.a[0].absorbed);
        }
        int order[4]={0,1,2,3};
        do{
            Lagoon t=s;
            for(int i=0;i<4;i++){
                t.a[i]=s.a[order[i]];
                std::memcpy(t.sat[i],s.sat[order[i]],sizeof t.sat[i]);
            }
            uptake(t);ledger13(t,false);same_pool_ledger(ref,t);
            for(int i=0;i<4;i++){
                assert(!std::memcmp(&t.a[i],&ref.a[order[i]],sizeof(Animal)));
                assert(!std::memcmp(t.sat[i],ref.sat[order[i]],sizeof t.sat[i]));
                assert(t.multi_pos_ticks[i]==ref.multi_pos_ticks[order[i]]);
            }
            ++perms;
        }while(std::next_permutation(order,order+4));
        Lagoon neg=s;
        for(int k=0;k<S;k++)neg.eps[k]=-neg.eps[k];
        uptake(neg);ledger13(neg,false);same_pool_ledger(ref,neg);
        assert(!std::memcmp(ref.sat,neg.sat,sizeof ref.sat));
        for(int l=0;l<4;l++){
            assert(ref.a[l].income==neg.a[l].loss&&ref.a[l].loss==neg.a[l].income);
            assert(ref.a[l].absorbed==neg.a[l].absorbed);
        }
        ++blind;
        for(int l=0;l<4;l++){
            s.a[l].p=centre(s,(j+1+l)%NV);
            if(l==1)s.a[l].e=0;
        }
        Lagoon after=s;uptake(after);ledger13(after,false);
        for(int l=0;l<4;l++)for(int k=0;k<S;k++)
            assert(after.sat[l][k]==pos(s.sat[l][k]-(l==1?0:48)));
        ++clear;
    }
    assert(low_stock>0&&heterogeneous>0&&equiv==16&&perms==384&&blind==16&&clear==16);
    std::printf("{\"inhibition\":true,\"zero_sat_w18\":%d,\"permutations\":%d,\"blind_to_signs\":%d,\"clear_once\":%d,\"limited_takes\":%d,\"unequal_seats\":%d,",equiv,perms,blind,clear,low_stock,heterogeneous);
}
#else
static void check_uptake(){std::printf("{\"inhibition\":false,");}
#endif
