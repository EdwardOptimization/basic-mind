// Descriptive isolated-axon preparation. These measurements are NOT part of
// the pre-registered test family. The cortex and the reactor are not run.
// No cue reward: each output sees only its own efference and signed stretch.
#include "terminal.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cassert>
using namespace tide;
struct Ports {
    int at[INPUTS],polarity[INPUTS];
    void draw(int n,U& r) {
        for(int i=0;i<n;i++){
            int j=roll(r)%(i+1);
            if(i!=j)at[i]=at[j];
            at[j]=i;
            polarity[i]=1-2*int(roll(r)&1);
        }
    }
};
struct InFlight{
    int v[4][INPUTS]{};
};
struct Sum{
    L signed_push,requested_abs, delivered_abs, signs, count, zeros;
    void add(int want,int actual) {
        signed_push+=want>0?actual:-actual;
        requested_abs+=ab(want);delivered_abs+=ab(actual);
        signs+=(want*actual>0);count++;zeros+=(actual==0);
    }
};
int main(int argc,char** argv) {
    assert(argc==2);
    int8_t g[96];
    FILE* file=fopen(argv[1],"rb");
    assert(file && fread(g,1,sizeof g,file)==sizeof g && fgetc(file)==EOF);fclose(file);
    printf("sensors,actuators,plastic,epoch,window,pins,zero,matched,signed_push,absolute_push,absolute_request\n");
    for(int na=1;na<=6;na++){
        int ns=4*na;
        for(int plastic=0;plastic<3;plastic++){
            Sum total[2][2]{};
            for(int w=0;w<81;w++){
                int da=1+w%3, ds=1+w/3%3;
                U seed=mix(1200900000u+na*1000u+U(w));
                Junction net;innervate(net,roll(seed));
                Ports aff{},eff{};
                InFlight input{},output{};
                // Source pin identities and polarities are only used by this
                // external bench to connect each physical route and score it.
                for(int t=0;t<512;t++){
                    if(t%256==0){aff.draw(ns,seed);eff.draw(na,seed);}
                    int drive[INPUTS]{},muscle[OUTPUTS]{};
                    for(int i=0;i<ns;++i)drive[i]=(roll(seed)&1)?672:-672;
                    int epoch=t/256;
                    route(net,g,ns,na,drive,input.v[(4+t-ds)&3],0,
                          plastic==1 || (plastic==2&&!epoch),muscle);
                    int* relayed=output.v[t&3];
                    int* arrival=input.v[t&3];
                    for(int i=0;i<ns;i++)arrival[i]=0;
                    for(int d=0;d<na;d++){
                        int axon=aff.at[d],end=eff.at[d],joint=eff.polarity[d]*muscle[end];
                        relayed[d]=joint;
                        arrival[axon]=aff.polarity[d]*output.v[(4+t-da)&3][d];
                        int age=t%256;
                        int want=aff.polarity[d]*drive[axon];
                        if(age<16 || age>=128)total[epoch][age>=128].add(want,joint);
                    }
                }
            }
            for(int ep=0;ep<2;ep++)for(int a=0;a<2;a++){
                Sum& b=total[ep][a];
                assert(b.count==81*na*(a?128:16));
                printf("%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld\n",ns,na,plastic,ep,a,
                    (long long)b.count,(long long)b.zeros,(long long)b.signs,
                    (long long)b.signed_push,(long long)b.delivered_abs,(long long)b.requested_abs);
            }
        }
    }
}
