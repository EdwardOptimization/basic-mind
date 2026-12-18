#include "trial.cpp"
#include <sys/resource.h>
#include <omp.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <vector>
#ifdef NDEBUG
#error assertions required
#endif
using namespace tide;
static_assert(sizeof(DNA)==80 && sizeof(Ledger)==14*sizeof(int) && sizeof(Spec)==5*sizeof(int));
static_assert(T==768 && CAP==1024 && sizeof(L)==8 && S==6);
static_assert(PACKAGE_EVO_CAP==16);
constexpr int limits[4]={16,64,256,1024};
struct MatchArena { Pool p[4]; Habitat scene; Transit delay[4]; Patch film[4]; };
static_assert(std::is_trivially_copyable_v<MatchArena>);
struct Seat {
    L cap,key,x,y,mass,drag,ds,da,eye,limb,cell_ticks,peak_n;
    L thrust_ticks,peak_mount,peak_reach,end_mount,end_reach,accel_ticks;
    L multi_pos_ticks,over16_ticks,internal_cell_ticks;
    L ledger[14];
    Diagnostics diag;
};
struct Game {
    L seed,salt,ticks,photons,water0,water,net_water;
    L eps[S],initial_pool[S],initial_store[S],pool[S],store[S],vent_out[S],drain_out[S],draw[S];
    Seat seat[4];
};
struct Row {
    L pkg,fmt,cap,island,w,focal,n_games,mask0,four_d_R,four_d_cellticks;
    L gene_island[4]; Game game[2]; Output solo; Window windows[8],cycles[3];
};
struct Replay {int stock0[S],store96[8][S],positive96[8],eps[S],over16_ticks,internal_cell_ticks,multi_pos_ticks;};
static_assert(sizeof(Replay)==71*sizeof(int));
struct Check {
    L threads,nice,main_stack,omp_stack,pool_bytes,arena_bytes;
    Game generation0[4][16][16],generation31[4][16][16],equal_cap[4][16];
    L scalar_ledger[4][16][4][14],pool_equal[4][16];
    Row f2_equal[16];
    Replay replay[2][4][16][16][4];
};
static_assert(sizeof(Seat)==42*8 && sizeof(Game)==223*8 && sizeof(Row)==ROW_BYTES && sizeof(Check)==CHECK_BYTES);
static void copy_ledger(L* dst,const Ledger& src){
    int raw[14];std::memcpy(raw,&src,sizeof raw);
    for(int i=0;i<14;i++)dst[i]=raw[i];
}
static void totals(const Habitat& h,Game& g){
    g.ticks=h.clock;g.water0=h.water0;g.net_water=h.boundaryV;
    for(int j=0;j<h.nodes;j++){
        const auto& b=h.b[j];
        g.water+=b.water;
        if(b.kind==1)g.store[b.band]+=b.store;
        for(int k=0;k<S;k++)g.pool[k]+=b.m[k];
    }
    assert(g.water==g.water0+g.net_water);
    for(int k=0;k<S;k++){
        g.eps[k]=h.eps[k];g.initial_pool[k]=h.pool0[k];g.initial_store[k]=h.stock0[k];
        g.vent_out[k]=h.ventOut[k];g.drain_out[k]=h.drainOut[k];g.draw[k]=h.extracted[k];
        assert(g.initial_pool[k]+g.initial_store[k]==g.pool[k]+g.store[k]+g.vent_out[k]+g.drain_out[k]+g.draw[k]);
    }
}
// Same order as scalar_match. Only caps[i] replaces k.cap at tick. Stats never enter the state.
static void pvp_match(const DNA* genes,const int caps[4],Spec k,MatchArena& heap,Game& g,Ledger* result,Replay* replay=nullptr){
    assert(k.mode==4 && k.cap==16 && k.ecology==1);
    std::memset(&heap,0,sizeof heap);
    g=Game{};g.seed=k.seed;g.salt=k.salt;
    auto& p=heap.p;auto& scene=heap.scene;auto& delay=heap.delay;auto& film=heap.film;
    initialize(scene,k,4);
    g.photons=scene.photons;
    for(int i=0;i<4;i++){
        const Animal& a=scene.a[i];
        germ(p[i],birthkey(k.salt,i));
        assert(a.e==BIRTH && p[i].n==1 && p[i].z[0].degree==0);
        g.seat[i]=Seat{caps[i],birthkey(k.salt,i),a.p.x,a.p.y,a.mass,a.drag,a.ds,a.da,a.eye,a.limb,0,p[i].n};
        wiring_health(p[i],g.seat[i].peak_mount,g.seat[i].peak_reach);
    }
    int prev_income[4]={};
    for(int t=0;t<T;t++){
        int charge[4]={};V u[4]={};bool alive=false;
        for(int i=0;i<4;i++){
            auto& a=scene.a[i];
            if(a.e){
                alive=true;Sense f;see(scene,i,film[i],f);
                g.seat[i].cell_ticks+=p[i].n;
                g.seat[i].over16_ticks+=p[i].n>16;
                for(int h=0;h<p[i].n;h++)
                    g.seat[i].internal_cell_ticks+=!p[i].z[h].na && !p[i].z[h].no;
                g.seat[i].diag.before(p[i],genes[i],a.e,caps[i]);
                Motor out=tick(p[i],genes[i],afferent(delay[i],f,a,t),a.flow,a.e,caps[i],Intact,charge[i]);
                Seat& stat=g.seat[i];
                stat.diag.after(p[i],caps[i]);
                if(p[i].n>stat.peak_n){
                    stat.peak_n=p[i].n;
                    wiring_health(p[i],stat.peak_mount,stat.peak_reach);
                }
                assert(p[i].n>=1 && p[i].n<=caps[i]);
                V thrust0=thrust(out);stat.thrust_ticks+=(norm2(thrust0)>0);
                u[i]=efferent(delay[i],thrust0,a,t);
                stat.accel_ticks+=(norm2(scale(u[i],1,a.mass))>0);
            }
        }
        if(!alive&&!replay)break; // GPU material windows include postmortem environmental ticks.
        // The unmodified uptake function has no in-state observer. Its independent water snapshot
        // advances only the finite volumes; the real step supplies post-motion positions.
        static thread_local auto water_copy=std::make_unique<Lagoon>();
        Lagoon& water=*water_copy;water=scene;tide_step(water);ledger13(water,false);
        int previous[4],earn[4],lose[4];
        for(int i=0;i<4;i++){
            previous[i]=scene.a[i].absorbed;earn[i]=scene.a[i].income;lose[i]=scene.a[i].loss;
        }
        advance(scene,u,charge);
        for(int i=0;i<4;i++){
            const auto& a=scene.a[i];
            assert(a.e==pos(BIRTH+a.income-a.loss-BASE*a.aliveTicks-a.motor-a.rent-a.hurt));
            // A death inside uptake necessarily entails a strictly positive mass.
            const bool fed=a.e>0 || a.absorbed>previous[i];
            int positives=0,plus=0,minus=0;
            if(fed){
                const int j=boxof(scene,a.p);
                int count=0;
                for(int h=0;h<4;h++){
                    const auto& b=scene.a[h];
                    count+=((b.e>0||b.absorbed>previous[h]) && boxof(scene,b.p)==j);
                }
                assert(count>=1);
                // W18 uses identical per-species take for every living seat in j.
                for(int k=0;k<S;k++){
                    int delta=water.b[j].m[k]-scene.b[j].m[k];
                    assert(delta>=0 && delta%count==0);
                    int amount=delta/count;
                    if(scene.eps[k]>0){plus+=amount;positives+=amount>0;}else minus+=amount;
                }
            }
            assert(a.income==earn[i]+plus && a.loss==lose[i]+minus && a.absorbed==previous[i]+plus+minus);
            g.seat[i].multi_pos_ticks+=int(positives>=2);
        }
        if(replay&&(t+1)%96==0){
            int w=t/96;
            for(int i=0;i<4;i++){
                Replay& r=replay[i];
                for(int k=0;k<S;k++){r.stock0[k]=scene.stock0[k];r.eps[k]=scene.eps[k];}
                for(const auto& b:scene.b)if(b.kind==1)r.store96[w][b.band]=b.store;
                r.positive96[w]=scene.a[i].income-prev_income[i];prev_income[i]=scene.a[i].income;
                r.over16_ticks=g.seat[i].over16_ticks;
                r.internal_cell_ticks=g.seat[i].internal_cell_ticks;
                r.multi_pos_ticks=g.seat[i].multi_pos_ticks;
            }
        }
        L diff=0;
        for(const auto& a:scene.a)diff+=a.absorbed;
        for(int v:scene.extracted)diff-=v;
        assert(diff==0 && scene.clock==t+1);
    }
    for(int i=0;i<4;i++){
        const auto& a=scene.a[i];
        assert(a.absorbed==a.income+a.loss);
        assert(a.e==pos(BIRTH+a.income-a.loss-BASE*a.aliveTicks-a.rent-a.motor-a.hurt));
        assert(p[i].n==1+p[i].divisions-p[i].deaths);
        wiring_health(p[i],g.seat[i].end_mount,g.seat[i].end_reach);
        g.seat[i].diag.done(p[i],a.rent,g.seat[i].cell_ticks);
        result[i]=finish(a,p[i]);
        copy_ledger(g.seat[i].ledger,result[i]);
    }
    totals(scene,g);
}
static int seats(int w){
    return (w%4==1)?3:((w%4==3)?9:5);
}
static void run_row(const DNA* champions,int seed,int salt,int island,int w,int fmt,int cap,MatchArena& arena,Row& r,Tape* tape=nullptr,Continuous* cf=nullptr){
    const int f=w%4;
    const bool swap=fmt==1;
    r=Row{};r.pkg=PACKAGE_ID;r.fmt=fmt;r.cap=cap;r.island=island;r.w=w;
    for(int j=0;j<4;j++)r.gene_island[j]=island;
    if(fmt>=2){
        r.focal=0;r.n_games=1;r.mask0=1;
        if(fmt==2){
            assert(tape&&cf);
            tape->pkg=cf->pkg=PACKAGE_ID;tape->cap=cf->cap=cap;
            tape->island=cf->island=island;tape->w=cf->w=w;tape->seed=cf->seed=seed;
        }
        play(Trial{seed,4,cap,fmt==3?Silent:Intact,1,0,champions[island]},r.solo,r.windows,r.cycles,tape,cf);
        if(cf)assert(std::memcmp(&cf->native,&r.solo,sizeof(Output))==0);
        return;
    }
    r.focal=swap?-1:f;r.n_games=swap?2:1;r.mask0=swap?seats(w):(1<<f);
    DNA genes[4];for(auto& g:genes)g=champions[island];
    for(int a=0;a<r.n_games;a++){
        int mask=a?(15^int(r.mask0)):int(r.mask0),caps[4];Ledger result[4];
        for(int i=0;i<4;i++)caps[i]=((mask>>i)&1)?cap:16;
        pvp_match(genes,caps,{seed,4,salt,16,1},arena,r.game[a],result);
        if(swap)for(int i=0;i<4;i++){
            L sign=((mask>>i)&1)?1:-1;
            r.four_d_R+=sign*result[i].surplus;
            r.four_d_cellticks+=sign*r.game[a].seat[i].cell_ticks;
        }
    }
}
struct Training { Spec spec; DNA dna[4]; };
static_assert(sizeof(Training)==340);
static void runtime(){
    assert(getpriority(PRIO_PROCESS,0)==19 && omp_get_num_threads()==16);
}
static int fixture_salt(int w){
    int salt=(768000000+w)^0x54dbdc4;
    assert(w>=0&&w<16&&salt>=680230336&&salt<=680230351&& (w||salt==680230340));
    return salt;
}
static void fixtures(const DNA* champions){
    auto c=std::make_unique<Check>();
    struct rlimit lim;
    assert(getrlimit(RLIMIT_STACK,&lim)==0 && lim.rlim_cur>=64UL*1024*1024);
    assert(!std::strcmp(std::getenv("OMP_STACKSIZE"),"64M"));
    c->main_stack=lim.rlim_cur;c->omp_stack=64*1024*1024;c->nice=19;
    c->pool_bytes=sizeof(Pool);c->arena_bytes=sizeof(MatchArena);
    std::vector<Training> training(2048);
    assert(std::fread(training.data(),sizeof(Training),2048,stdin)==2048 && std::fgetc(stdin)==EOF);
    if(TRAINED_HERE)for(int ix=0;ix<2048;ix++){
        const auto& a=training[ix];
        assert(a.spec.seed>=764000000&&a.spec.seed<=768999999);
        assert(a.spec.salt>=764000000&&a.spec.salt<=768999999);
        assert(a.spec.mode==4&&a.spec.cap==PACKAGE_EVO_CAP&&a.spec.ecology==1);
        int key=764000000+(ix/256%4)*1000000+(ix/1024)*310000;
        assert(a.spec.seed-key>=0&&a.spec.seed-key<16);
        assert(a.spec.salt>=key+1000&&a.spec.salt<=key+1255);
    }
    assert((768000000^0x54dbdc4)==680230340);
    #pragma omp parallel num_threads(16)
    {
        runtime();
        std::unique_ptr<MatchArena> arena(new MatchArena);
        #pragma omp single
        c->threads=omp_get_num_threads();
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<(TRAINED_HERE?2048:0);i++){
            const auto& a=training[i];const int caps[]={a.spec.cap,a.spec.cap,a.spec.cap,a.spec.cap};Ledger out[4];
            auto& games=i<1024 ? c->generation0 : c->generation31;
            pvp_match(a.dna,caps,a.spec,*arena,games[i/256%4][i/16%16][i%16],out,c->replay[i/1024][i/256%4][i/16%16][i%16]);
        }
        #pragma omp for schedule(dynamic,1)
        for(int w=0;w<16;w++){
            Row& row=c->f2_equal[w];
            run_row(champions,768000000+w,fixture_salt(w),w%4,w,1,16,*arena,row);
            assert(!std::memcmp(&row.game[0],&row.game[1],sizeof(Game)));
            assert(!row.four_d_R && !row.four_d_cellticks);
        }
    }
    // scalar_match itself uses automatic Pool[4] and Habitat. Run only on the main
    // thread, with >=64 MiB main stack and zero auto-init, independently of the heap.
    assert(!omp_in_parallel() && omp_get_thread_num()==0);
    std::unique_ptr<MatchArena> arena(new MatchArena);
    std::unique_ptr<Pool[]> reference(new Pool[4]);
    for(int j=0;j<4;j++)for(int w=0;w<16;w++){
        Training a{};a.spec={768000000+w,4,fixture_salt(w),16,1};for(int i=0;i<4;i++)a.dna[i]=champions[i];
        int h=limits[j],caps[]={h,h,h,h};Ledger out[4],original[4];
        pvp_match(a.dna,caps,a.spec,*arena,c->equal_cap[j][w],out);
        Spec spec=a.spec;spec.cap=h;
        std::memset(reference.get(),0,4*sizeof(Pool));
        scalar_match(a.dna,spec,original,reference.get(),T);
        assert(!std::memcmp(out,original,sizeof out));
        assert(!std::memcmp(arena->p,reference.get(),4*sizeof(Pool)));
        for(int i=0;i<4;i++)copy_ledger(c->scalar_ledger[j][w][i],original[i]);
        c->pool_equal[j][w]=1;
    }
    assert(std::fwrite(c.get(),sizeof(Check),1,stdout)==1);
}
int main(int argc,char**argv){
    assert(argc>=2 && getpriority(PRIO_PROCESS,0)==19);
    DNA genes[4];FILE* fp=std::fopen("genes.bin","rb");
    assert(fp && std::fread(genes,80,4,fp)==4 && std::fgetc(fp)==EOF);
    std::fclose(fp);
    if(!std::strcmp(argv[1],"check")){
        assert(argc==2);fixtures(genes);return 0;
    }
    assert(argc>=4 && !(argc%2));int base=std::atoi(argv[1]);
    assert(base==640000000 || base==688000000);
    int blocks=(argc-2)/2;
    std::vector<Row> raw(blocks*1024);
    std::vector<int> offset(blocks,-1);
    int aux=0;
    for(int i=0;i<blocks;i++)if(std::atoi(argv[2+2*i])==2){offset[i]=aux;aux+=1024;}
    std::vector<Tape> tape(aux);
    std::vector<Continuous> cf(aux);
    #pragma omp parallel num_threads(16)
    {
        runtime();
        std::unique_ptr<MatchArena> arena(new MatchArena);
        #pragma omp for schedule(dynamic,1)
        for(int k=0;k<blocks*1024;k++){
            int which=k/1024,w=k%256,i=(k/256)%4;
            int fmt=std::atoi(argv[2+2*which]),cap=std::atoi(argv[3+2*which]);
            assert(fmt>=0 && fmt<=3 && (fmt!=3 || base==640000000));
            assert(cap==16 || cap==64 || cap==256 || cap==1024);
            assert(fmt!=1 || cap>16);
            int loc=offset[which]+k%1024;
            run_row(genes,base+w,(base+w)^0x54dbdc4,i,w,fmt,cap,*arena,raw[k],
                    fmt==2?&tape[loc]:nullptr,fmt==2?&cf[loc]:nullptr);
        }
    }
    assert(std::fwrite(raw.data(),sizeof(Row),raw.size(),stdout)==raw.size());
    if(aux){
        assert(std::fwrite(cf.data(),sizeof(Continuous),cf.size(),stdout)==cf.size());
        assert(std::fwrite(tape.data(),sizeof(Tape),tape.size(),stdout)==tape.size());
    }
}
