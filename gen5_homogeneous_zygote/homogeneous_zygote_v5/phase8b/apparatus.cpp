// Mechanics verification only. No candidate DNA or selected assay identifiers.
#include "plants.hpp"
#include <cassert>
using namespace assays;
int main(){
    assert(mj_version()==mjVERSION_HEADER);
    for(int dom=0;dom<3;++dom){
        int empty=0,cleared=0,broken=0,stops=0,coupled=0,gravity=0;
        for(int j=0;j<64;++j){
            Plant plant(dom,61000000u+dom*10000u+j);
            if(dom==0){
                const mjData *d=plant.d;
                plant.reset(0);
                gravity+=int(std::abs(d->qfrc_bias[1])>1.e-4);
                mjtNum mass[16]; mj_fullM(plant.m,d,mass); coupled+=int(abs(mass[6])>1.e-9);
            }
            int possible=0,fragile=0;
            for(int a=0;a<=20;++a){
                double addr=double(a)/20.;
                plant.reset(0);
                Proof hash; int good=0,failed=0,contact=0;
                for(int t=0;t<STEPS;++t){
                    int u[MA]{},seen[MS]{};
                    plant.observe(t,seen);
                    for(int k=0;k<plant.na;++k){
                        const auto &pin=plant.output[0].wire[k];
                        double ideal=0;
                        if(dom<2 && k==0) {
                            ideal=addr*plant.side;
                            if(dom==1 && a<14 && plant.d->qpos[2]*plant.side>plant.stop*.55)ideal*=.08;
                        }
                        if(dom==2){
                            double controller[]={1.,-.75,.7,-.62};
                            ideal=controller[k]*plant.mode*addr;
                        }
                        u[pin.from]=sample((ideal-pin.offset)/pin.gain*pin.sign);
                    }
                    Incident ev=plant.advance(t,u,hash); contact|=ev.touched;good|=ev.goal;
                    if(ev.shattered){failed=1; break;}
                }
                if(a==0) empty+=good;
                possible|=good&&!failed;
                fragile|=failed;
                stops+=contact;
                if(dom<2 && good) assert(contact);
            }
            cleared+=possible; broken+=fragile;
        }
        std::printf("H%d fixtures=64 goal_zero_input=%d feasible=%d overload=%d contact_trials=%d gravity=%d coupling=%d\n",
                    dom+1,empty,cleared,broken,stops,gravity,coupled);
        assert(empty==0);
        if(!dom) assert(coupled==64 && gravity==64);
        assert(cleared>32 && broken>0);
    }
}
