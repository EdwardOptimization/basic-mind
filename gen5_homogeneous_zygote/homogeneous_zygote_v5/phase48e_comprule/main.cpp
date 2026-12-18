#include "arena.hpp"
#include <atomic>
#include <sys/resource.h>
#include <sys/stat.h>
using std::vector;
using std::to_string;

static void fixtures() {
    auto raw=load<int8_t>("synthetic.bin",2*5571);
    Program hand{},dense{};
    hand.load(raw.data());dense.load(raw.data()+5571);
    auto stimuli=load<Public>("stimuli.bin",32);
    auto tape=load<double>("synthetic_world.bin",World::width(84,1));
    Work workspace;
    vector<double> trace;
    vector<int32_t> counts;
    for(int k:{1,2,3,4,6}) {
        Grid grid(k*k);
        CellState x{};
        for(int j=0;j<=k*k;++j) {
            Public flash{};
            flash.s[1][j%4]=1;flash.s[0][j%4]=-1;
            flash.ctx[0]=1;flash.contact[1]=1;flash.f=1;
            local(x,grid,hand,workspace,flash);
            int total=0;
            for(int i=0;i<k*k;++i) {
                CHECK(x.x[i][5]==double(i<=j));
                total+=int(x.x[i][5]);
            }
            CHECK(total==min(j+1,k*k));
            counts.push_back(total);
            for(int t=0;t<14;++t)local(x,grid,hand,workspace,Public{});
        }
        for(auto p:{&hand,&dense}) {
            CellState y{};
            for(auto& u:stimuli) {
                double a[2];
                double d=local(y,grid,*p,workspace,u,a);
                for(int i=0;i<k*k;++i)for(double s:y.x[i])trace.push_back(s);
                trace.push_back(a[0]);trace.push_back(a[1]);trace.push_back(d);
            }
        }
    }
    output("occupancy.bin",counts);
    output("parity.bin",trace);
    vector<Book> ledgers;
    vector<Frame> frames;
    vector<double> snapshots;
    for(int id=0;id<=Tissue;++id) {
        slot=id;world=0;
        Job job{id,id,id==Tissue?0:-1,id==Tissue?4:1,id==Tissue?4:1,2,0};
        Controller ctl{id,Grid(job.n),&hand,workspace};
        World w{84,1,tape.data()};
        vector<Frame> f(job.length()),g(job.length());
        vector<Book> b(job.D()+job.B()),c(b.size());
        vector<double> s(job.D()*job.neurons()),t(s.size());
        simulate(job,w,ctl,f.data(),b.data(),s.data());
        simulate(job,w,ctl,g.data(),c.data(),t.data());
        CHECK(!std::memcmp(f.data(),g.data(),f.size()*sizeof(Frame)));
        CHECK(!std::memcmp(b.data(),c.data(),b.size()*sizeof(Book)));
        CHECK(!std::memcmp(s.data(),t.data(),s.size()*sizeof(double)));
        ledgers.insert(ledgers.end(),b.begin(),b.end());
        frames.insert(frames.end(),f.begin(),f.end());
        snapshots.insert(snapshots.end(),s.begin(),s.end());
    }
    output("fixtures.book",ledgers);
    output("fixtures.trace",frames);
    output("fixtures.state",snapshots);
    std::puts("synthetic C++: 1-by-1, forward trace, 8 controllers, 40 demonstrations + 64 tests PASS");
}
static void production(const string& stage) {
    if(stage=="fresh"){
        struct stat info{};
        CHECK(stat("../RECHECK_LOCK.json",&info)==0 && (info.st_mode&0777)==0444);
        CHECK(stat("../RESERVE.json",&info)==0 && (info.st_mode&0777)==0444);
        CHECK(stat("START.json",&info)==0);
    } else CHECK(stage=="dev");
    auto bin=load<int8_t>("../programs.bin",19*5571);
    vector<Program> bank(19);
    for(int i=0;i<19;++i)bank[i].load(bin.data()+i*5571);
    std::ifstream in("grid.txt");
    vector<Job> jobs;
    Job j{};
    while(in>>j.id>>j.model>>j.program>>j.kfee>>j.n>>j.m>>j.clone) {
        CHECK(j.id>=0 && j.id<277);
        CHECK(j.model>=0 && j.model<=Tissue);
        CHECK((j.model==Tissue && j.program>=0 && j.program<19) || (j.model<Tissue && j.program==-1));
        CHECK(j.clone?j.n==1:j.n==j.kfee);
        CHECK(j.m==2 || j.m==8 || j.m==24);
        jobs.push_back(j);
    }
    CHECK(in.eof() && !jobs.empty());
    CHECK(stage=="fresh" || jobs.size()==277);
    vector<vector<double>> tapes(25);
    for(int m:{2,8,24})tapes[m]=load<double>("M"+to_string(m)+".bin",128*World::width(36*m+12,m==2?1:4));
    std::stable_sort(jobs.begin(),jobs.end(),[](const Job& a,const Job& b){
        return a.length()*a.n>b.length()*b.n;
    });
    std::atomic<int> done(0);
    const double t0=omp_get_wtime();
    #pragma omp parallel
    {
        CHECK(omp_get_num_threads()==16);
        auto workspace=std::make_unique<Work>();
        #pragma omp for schedule(dynamic,1)
        for(int ii=0;ii<int(jobs.size());++ii) {
            const Job job=jobs[ii];
            slot=job.id;
            Controller ctl{job.model,Grid(job.n),job.program<0?nullptr:&bank[job.program],*workspace};
            int T=job.T(),Q=job.Q();
            vector<Frame> f(128*job.length());
            vector<Book> b(128*(job.D()+job.B()));
            vector<double> s(128*job.D()*job.neurons());
            for(world=0;world<128;++world) {
                World w{T,Q,tapes[job.m].data()+World::width(T,Q)*world};
                simulate(job,w,ctl,f.data()+world*job.length(),
                        b.data()+world*(job.D()+job.B()),s.data()+world*job.D()*job.neurons());
            }
            auto path="raw/"+to_string(job.id);
            output(path+".trace",f);output(path+".book",b);output(path+".state",s);
            int n=++done;
            if(n==1 || n%40==0 || n==int(jobs.size())){
                std::printf("%s closed loop %d/%zu slices %.3f s\n",stage.c_str(),n,jobs.size(),omp_get_wtime()-t0);
                std::fflush(stdout);
            }
        }
    }
    CHECK(done==int(jobs.size()));
}
int main(int argc,char** argv) {
    CHECK(argc==2);CHECK(getpriority(PRIO_PROCESS,0)==19);
    CHECK(omp_get_max_threads()==16 && !omp_get_dynamic());
    CHECK(std::getenv("CUDA_VISIBLE_DEVICES") && !*std::getenv("CUDA_VISIBLE_DEVICES"));
    string mode=argv[1];
    if(mode=="fixtures")fixtures();
    else production(mode);
    return 0;
}
