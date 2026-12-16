#include "match.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cassert>
#include <vector>
using namespace tide;
int main(int argc,char** argv){
    DNA g{}; FILE* file=fopen(argv[1],"rb");assert(file);
    assert(1==fread(&g,sizeof(g),1,file));fclose(file);
    for(int test=0;test<=1;test++){
        using Clock=std::chrono::steady_clock;
        std::vector<long long> durations;
        Pool p{};Scene s{};Patch lag{};
        long long check=0;int high=0;
        for(int episode=0;episode<10;episode++){
            create(s,{1200610000+episode,4,0,0},1);lag={};germ(p,69+episode);
            // Build the stress scene solely for measuring the online time.
            if(test){
                p.n=CAP;p.bonded=CAP*FAN;p.created=ROOTS-8;
                for(int i=0;i<CAP;i++){
                    Cell& c=p.z[i];c=Cell{};c.degree=FAN;c.na=i<BUNDLES?A:0;c.no=i<M_UNITS?O:0;
                    for(int j=0;j<FAN;j++)c.in[j].src=(i+1+j)%CAP;
                    for(int j=0;j<4;j++)c.quad[j]=j;if(c.na)c.aff.src=i;
                    if(c.no)c.out.src=i;p.sensory[0]=p.sensory[1]=~uint64_t(0);p.sensory[2]=0xffffffffu;p.muscular=M_UNITS;
                }
            }
            Pool full=p;auto& a=s.a[0];Cable path; wire(path,1200600000+U(episode),4);
            for(int t=0;t<T&&a.e;t++){
                Sense f;see(s,0,lag,f);
                if(test){p=full;a.e=BIRTH;}
                int cost=0;high=hi(high,p.n);
                const auto start=Clock::now();
                convey(path,f);auto u=nerve(p,path,g,readout(path),a.flow,a.e,CAP,Intact,cost);
                const auto finish=Clock::now();
                check+=u.x+u.y+cost;
                if(episode>=2)durations.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(finish-start).count());

                advance(s,&u,&cost);
            }
        }
        std::sort(durations.begin(),durations.end());
        int n=durations.size();assert(n>0&&(!test||n>=6000));
        printf("%d %d %d %lld %lld %lld %lld\n",test,n,high,durations[n/2],durations[n*95/100],durations[n*99/100],check);
    }
}
