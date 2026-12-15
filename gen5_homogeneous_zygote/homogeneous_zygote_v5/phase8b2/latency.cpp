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
        for(int episode=0;episode<128;episode++){
            create(s,{901000+episode,2,0,0},1);lag={};germ(p,69+episode);
            // Optional microbenchmark only. Copy the identical seed to saturate
            // storage and populate six incoming bundles. No scientific readout.
            if(test){
                p.n=32;p.bonded=32*6;
                for(int i=0;i<32;i++){
                    p.z[i]=Cell{};p.z[i].degree=6;
                    for(int j=0;j<6;j++)p.z[i].src[j]=(i+1+j)%32;
                }
            }
            auto& a=s.a[0];
            for(int t=0;t<T&&a.e;t++){
                Sense f;see(s,0,lag,f);
                if(test)for(int j=0;j<p.n;j++){
                    p.z[j].degree=6;for(int e=0;e<6;e++)p.z[j].src[e]=(j+1+e)%p.n;
                }
                int cost=0;high=hi(high,p.n);
                const auto start=Clock::now();
                auto z=tick(p,g,f,a.flow,a.e,32,Intact,cost);
                auto u=thrust(z);
                const auto finish=Clock::now();
                check+=u.x+u.y+cost;
                if(episode>=8)durations.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(finish-start).count());
                if(test)p.bonded=p.pruned+p.n*6;
                advance(s,&u,&cost);
            }
        }
        std::sort(durations.begin(),durations.end());
        int n=durations.size();assert(n>1000);
        printf("%d %d %d %lld %lld %lld %lld\n",test,n,high,durations[n/2],durations[n*95/100],durations[n*99/100],check);
    }
}
