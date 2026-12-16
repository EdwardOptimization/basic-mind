#include "kernel.hpp"
#include <cstdio>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cassert>
using namespace tide;
static Pool full,p;
int main(){
    U state=943221;DNA g{};for(auto&c:g.x)c=int(roll(state)%128)-64;
    germ(full,21837);int bill=0;
    for(int i=1;i<CAP;i++)divide_cell(full,full.z[i/2],i/2,bill,500000,g.x);
    full.bonded=CAP*FAN;
    for(int i=0;i<CAP;i++){
        auto& c=full.z[i];c.degree=FAN;
        for(int j=0;j<FAN;j++)c.in[j].src=(i+j+1)%CAP;
        for(auto&v:c.s)v=int(roll(state)%1024)-512;
    }
    std::vector<long long> ns;long long checksum=0;
    using clock=std::chrono::steady_clock;
    for(int i=0;i<1300;i++){
        p=full;Sense f{};f.quantum=6;f.noise=roll(state);
        for(auto& r:f.x)for(auto& v:r)v=roll(state)%1060;
        auto start=clock::now();
        auto m=tick(p,g,f,-550,85000,CAP,Intact,bill);
        auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
        checksum+=norm(thrust(m))+bill+p.z[i%CAP].activity;
        if(i>=100)ns.push_back(elapsed);
    }
    std::sort(ns.begin(),ns.end());
    printf("{\"cells\":%d,\"edges\":%d,\"samples\":%zu,\"p50_ns\":%lld,\"p95_ns\":%lld,\"p99_ns\":%lld,\"checksum\":%lld}\n",CAP,CAP*FAN,ns.size(),ns[600],ns[1140],ns[1188],checksum);
}
