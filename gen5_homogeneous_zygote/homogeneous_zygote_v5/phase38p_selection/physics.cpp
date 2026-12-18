// Only already frozen functions advance the scene. See match.hpp for the single game loop.
#include "kernel.hpp"
#include "tidal2d.hpp"
#include <omp.h>
#include <sys/resource.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <type_traits>
#include <limits>
#include <ctime>
#if defined(NDEBUG) || defined(__CUDACC__)
#error active assertions and CPU required
#endif
namespace tide {
struct Ticket {
    int island,w,match_idx,rot;
    Spec spec;
    int cand[4];
};
struct Seat {
    int seat,candidate;
    U birthkey_value;
    int x0,y0,mass,drag,ds,da,eye,limb;
    int ledger[14];
    int alive_cell_ticks,terminal_n,Z,Y,clip,deficit,energy_residual,R_residual;
};
struct Game {
    Ticket ticket;
    int ticks,ledger_checks;
    int water0,boundaryV,water,water_residual;
    int eps[6],pool0[6],stock0[6],boundaryM[6],pool[6],stock[6];
    int ventOut[6],drainOut[6],draw[6],solute_residual[6],boundary_residual[6];
    Seat seat[4];
};
struct State {
    Game* g;
    const DNA* dna;
    int expected[4],next;
};
static thread_local State current;
static inline void watch_flood(Lagoon& h,Spec k,int n){
    assert(n==4 && k.cap==16 && k.ecology==1 && k.mode==4);
    flood(h,k,n); // includes ledger13(h,true)
    ledger13(h,false);
    Game &g=*current.g;
    assert(h.clock==0 && h.n==4 && h.species==6 && h.nodes==49);
    for(int s=0;s<4;s++){
        const auto& a=h.a[s];
        auto& v=g.seat[s];
        v.seat=s;v.candidate=g.ticket.cand[s];
        v.x0=a.p.x;v.y0=a.p.y;v.mass=a.mass;v.drag=a.drag;v.ds=a.ds;v.da=a.da;v.eye=a.eye;v.limb=a.limb;
        assert(a.e==BIRTH && a.aliveTicks==0);
        current.expected[s]=1;
    }
    g.ledger_checks=1;
}
static inline Motor watch_tick(Pool& p,const DNA& dna,const Sense& f,int de,int stock,int cap,int cut,int& bill){
    int seat=int(&dna-current.dna);
    assert(seat>=0 && seat<4 && stock>0 && cap==16 && cut==Intact);
    assert(p.n>=1 && p.n<=16 && current.expected[seat]==1 && seat>=current.next);
    current.g->seat[seat].alive_cell_ticks+=p.n;
    current.expected[seat]=2;
    current.next=seat+1;
    return tick(p,dna,f,de,stock,cap,cut,bill);
}
static void close_scene(Lagoon& scene,Game& g){
    ledger13(scene,false);
    g.ledger_checks++;
    g.water0=scene.water0;g.boundaryV=scene.boundaryV;
    for(const auto& b:scene.b){
        g.water+=b.water;
        if(b.kind==1)g.stock[b.band]+=b.store;
        for(int k=0;k<S;k++)g.pool[k]+=b.m[k];
    }
    g.water_residual=g.water-g.water0-g.boundaryV;
    assert(g.water_residual==0);
    for(int k=0;k<S;k++){
        g.eps[k]=scene.eps[k];g.pool0[k]=scene.pool0[k];g.stock0[k]=scene.stock0[k];
        g.boundaryM[k]=scene.boundaryM[k];g.ventOut[k]=scene.ventOut[k];g.drainOut[k]=scene.drainOut[k];
        g.draw[k]=scene.extracted[k];
        g.solute_residual[k]=g.pool[k]+g.stock[k]+g.ventOut[k]+g.drainOut[k]+g.draw[k]-g.pool0[k]-g.stock0[k];
        g.boundary_residual[k]=g.stock0[k]-g.stock[k]-g.ventOut[k]-g.drainOut[k]-g.boundaryM[k];
        assert(!g.solute_residual[k] && !g.boundary_residual[k]);
    }
}
static inline void watch_advance(Lagoon& scene,const V* u,const int* rent){
    Game& g=*current.g;
    assert(current.next>0 && scene.clock==g.ticks);
    current.next=0;
    for(int s=0;s<4;s++)assert(current.expected[s]==(scene.a[s].e>0?2:0));
    advance(scene,u,rent); // includes ledger13(scene,false) every step
    ++g.ledger_checks;++g.ticks;
    assert(scene.clock==g.ticks);
    L draw=0,absorbed=0;
    bool any=false;
    for(int v:scene.extracted)draw+=v;
    for(int s=0;s<4;s++){
        const auto& a=scene.a[s];
        const L Z=L(a.income)-a.loss-L(BASE)*a.aliveTicks-a.motor-a.rent-a.hurt;
        assert(a.e==(Z+BIRTH<0?0:Z+BIRTH) && a.absorbed==a.income+a.loss);
        assert(a.e==0 || (current.expected[s]==2 && a.aliveTicks==g.ticks));
        current.expected[s]=a.e>0;
        absorbed+=a.absorbed;
        any|=(a.e>0);
    }
    assert(absorbed==draw);
    if(!any || g.ticks==T)close_scene(scene,g);
}
}
// The include guard leaves the frozen definitions above untouched. Observe exactly
// the three call sites in the original match driver, without a second trajectory.
#define flood watch_flood
#define tick watch_tick
#define advance watch_advance
#include "match.hpp"
#undef advance
#undef tick
#undef flood
using namespace tide;
static_assert(std::is_trivially_copyable_v<Game> && sizeof(Game)==GAME_BYTES && sizeof(Ticket)==TICKET_BYTES);
static_assert(sizeof(Seat)==33*4 && sizeof(DNA)==80 && sizeof(Ledger)==14*4 && sizeof(Spec)==5*4);
static_assert(sizeof(int)==4 && T==768 && BASE==51 && BIRTH==41000 && CAP==16 && S==6);
static double mono(){timespec t{};assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);return t.tv_sec+1.e-9*t.tv_nsec;}
static void play(const DNA* population,const Ticket& ticket,Game& g){
    assert(ticket.island>=0 && ticket.island<4);
    g.ticket=ticket;
    DNA genes[4];
    Ledger result[4]{};
    for(int s=0;s<4;s++){
        int row=ticket.cand[s];
        assert(0<=row && row<64);
        for(int j=0;j<s;j++)assert(ticket.cand[j]!=row);
        genes[s]=population[64*ticket.island+row];
    }
    current=State{&g,genes,{0,0,0,0},0};
    scalar_match(genes,ticket.spec,result);
    assert(g.ticks>0 && g.ticks<=T && g.ledger_checks==g.ticks+2);
    for(int s=0;s<4;s++){
        Seat& x=g.seat[s];
        auto& r=result[s];
        std::memcpy(x.ledger,&r,sizeof r);
        x.birthkey_value=birthkey(ticket.spec.salt,s);
        x.terminal_n=r.remaining>0?r.cells:0;
        x.Z=r.income-r.loss-BASE*r.steps-r.motor-r.rent-r.hurt;
        x.Y=r.remaining-BIRTH;
        x.clip=pos(-BIRTH-x.Z);
        x.deficit=pos(-x.Z);
        x.energy_residual=x.Y-x.Z-x.clip;
        x.R_residual=r.surplus-x.Z-x.deficit;
        assert(!x.energy_residual && !x.R_residual);
        assert(r.surplus==pos(r.remaining-BIRTH) && r.surplus==pos(x.Z));
        assert(r.steps>=1 && r.steps<=g.ticks && r.cells==1+r.births-r.lost);
        assert(r.cells>=1 && r.cells<=16 && r.steps<=x.alive_cell_ticks && x.alive_cell_ticks<=16*r.steps);
        if(r.remaining)assert(r.steps==T);
    }
    current={};
}
int main(int argc,char** argv){
    assert(argc==3 && std::getenv("CUDA_VISIBLE_DEVICES") && !*std::getenv("CUDA_VISIBLE_DEVICES"));
    int n=std::atoi(argv[1]);
    const double deadline=std::atof(argv[2]);
    assert(n==1024 || n==43008 || n==8192);
    rlimit lim{};
    assert(getrlimit(RLIMIT_STACK,&lim)==0 && lim.rlim_cur>=64ul*1024*1024);
    assert(std::strcmp(std::getenv("OMP_STACKSIZE"),"128M")==0);
    assert(omp_get_max_threads()==16 && !omp_get_dynamic() && getpriority(PRIO_PROCESS,0)==19);
    std::vector<DNA> population(4*64);
    std::vector<Ticket> tickets(n);
    std::vector<Game> games(n); // value-initialized zero accumulators
    assert(std::fread(population.data(),sizeof(DNA),256,stdin)==256);
    assert(int(std::fread(tickets.data(),sizeof(Ticket),n,stdin))==n && std::fgetc(stdin)==EOF);
    #pragma omp parallel
    {
        assert(omp_get_num_threads()==16 && !omp_get_dynamic() && getpriority(PRIO_PROCESS,0)==19);
        #pragma omp for schedule(dynamic,4)
        for(int j=0;j<n;j++){
            if(mono()>=deadline)std::_Exit(124);
            play(population.data(),tickets[j],games[j]);
        }
    }
    assert(int(std::fwrite(games.data(),sizeof(Game),n,stdout))==n);
    std::fprintf(stderr,"{\"games\":%d,\"threads\":16,\"nice\":19,\"dynamic\":false,\"main_stack\":%llu,\"omp_stack_mib\":128,\"pool_bytes\":%zu,\"game_bytes\":%zu,\"ledger_bytes\":%zu,\"assertions\":true}\n",n,(unsigned long long)lim.rlim_cur,sizeof(Pool),sizeof(Game),sizeof(Ledger));
}
