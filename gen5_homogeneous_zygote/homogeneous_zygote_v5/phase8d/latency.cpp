// Supplemental latency only. No world sampling or controller changes.
// Dense, nonzero, evolving tissue; excluded setup replenishes the measured fan.
#include "socket.hpp"
#include <algorithm>
#include <chrono>
#include <cassert>
#include <cstdio>
#include <vector>
using namespace tide;
int main(int argc,char** argv) {
    assert(argc==2);
    DNA dna{};auto input=fopen(argv[1],"rb");assert(input);
    assert(fread(&dna,1,sizeof dna,input)==sizeof dna);fclose(input);
    anonymous_bus::Socket o{};o.birth(24,6,71861,CAP,Intact);Pool& p=o.p;U seed=514193;
    p.n=CAP;p.muscular=M_UNITS;p.created=ROOTS-8;
    p.sensory[0]=p.sensory[1]=~uint64_t(0);p.sensory[2]=0xffffffffu;
    for(int i=0;i<CAP;i++) {
        Cell& c=p.z[i];c=Cell{};c.na=i<BUNDLES?A:0;c.no=i<M_UNITS?O:0;
        if(c.na)c.aff.src=i;
        for(int k=0;k<M;k++){c.quad[k]=k;c.s[k]=int(roll(seed)%2049)-1024;}
        for(auto& e:c.in){e.w=int(roll(seed)%1025)-512;e.trace=roll(seed)%1025;}
    }
    std::vector<long long> ns;
    using Clock=std::chrono::steady_clock;
    long long checksum=0;int nonzero=0;
    for(int t=0;t<2560;t++) {
        // Hold resource abundance constant. Restore edges before timing.
        for(int i=0;i<CAP;i++) {
            Cell& c=p.z[i];c.degree=FAN;
            for(int j=0;j<FAN;j++) c.in[j].src=(i+1+j)%CAP;
        }
        p.bonded=CAP*FAN;p.pruned=0;
        int seen[24],cmd[6];
        for(int& z:seen)z=int(roll(seed)%2049)-1024;
        o.stock=110000;o.flux=int(roll(seed)%1201)-600;
        auto begin=Clock::now();
        int bill=o.act(dna,seen,cmd);
        auto diff=Clock::now()-begin;
        assert(p.n==CAP&&p.muscular==M_UNITS);
        if(t>=512){
            ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(diff).count());
            nonzero+=cmd[0]!=0||cmd[1]!=0;for(auto z:cmd)checksum+=z;checksum+=bill;
        }
    }
    std::sort(ns.begin(),ns.end());
    printf("%d %d %lld %lld %lld %lld\n",int(ns.size()),nonzero,
        ns[ns.size()/2],ns[ns.size()*95/100],ns[ns.size()*99/100],checksum);
}
