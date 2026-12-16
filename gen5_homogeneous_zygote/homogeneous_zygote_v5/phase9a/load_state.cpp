// Supplemental latency only. No world sampling or controller changes.
// Dense, nonzero, evolving tissue; excluded setup replenishes the measured fan.
#include "match.hpp"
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
    Pool p{}; germ(p,71861);U seed=514193;
    p.n=CAP;p.muscular=M_UNITS;p.created=ROOTS-8;
    p.sensory[0]=p.sensory[1]=~uint64_t(0);p.sensory[2]=0xffffffffu;
    for(int i=0;i<CAP;i++) {
        Cell& c=p.z[i];c=Cell{};c.na=i<BUNDLES?A:0;c.no=i<M_UNITS?O:0;
        if(c.na)c.aff.src=i;
        for(int k=0;k<M;k++){c.quad[k]=k;c.s[k]=int(roll(seed)%2049)-1024;}
        for(auto& e:c.in){e.w=int(roll(seed)%1025)-512;e.trace=roll(seed)%1025;}
    }
    Pool start=p;Cable path;wire(path,1200630142,4);
    std::vector<long long> ns;
    using Clock=std::chrono::steady_clock;
    long long checksum=0;int nonzero=0;
    for(int t=0;t<2560;t++) {
        if(p.n!=CAP||p.muscular!=M_UNITS)p=start;
        // Hold resource abundance constant. Restore edges before timing.
        for(int i=0;i<CAP;i++) {
            Cell& c=p.z[i];c.degree=FAN;
            for(int j=0;j<FAN;j++) c.in[j].src=(i+1+j)%CAP;
        }
        p.bonded=CAP*FAN;p.pruned=0;
        Sense s{};s.noise=roll(seed);s.quantum=6;
        for(auto& row:s.x)for(auto& l:row)l=roll(seed)%1025;
        int flow=int(roll(seed)%1201)-600,bill=0;
        auto begin=Clock::now();
        convey(path,s); V m=nerve(p,path,dna,readout(path),flow,5*BIRTH,CAP,Intact,bill);
        auto diff=Clock::now()-begin;

        if(t>=512){
            ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(diff).count());
            nonzero+=norm2(m)>0;checksum+=m.x+7*m.y+bill;
        }
    }
    std::sort(ns.begin(),ns.end());
    printf("%d %d %lld %lld %lld %lld\n",int(ns.size()),nonzero,
        ns[ns.size()/2],ns[ns.size()*95/100],ns[ns.size()*99/100],checksum);
}
