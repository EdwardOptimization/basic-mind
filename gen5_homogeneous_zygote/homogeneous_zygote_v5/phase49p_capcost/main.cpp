#include "arena.hpp"
#include <atomic>
#include <sys/resource.h>
#include <sys/stat.h>
using std::vector;
using std::to_string;

static void production(const string& stage) {
    if(stage=="fresh"){
        struct stat info{};
        CHECK(stat("../../RECHECK_LOCK.json",&info)==0 && (info.st_mode&0777)==0444);
        CHECK(stat("../../RESERVE.json",&info)==0 && (info.st_mode&0777)==0444);
        CHECK(stat("../START.json",&info)==0);
    } else CHECK(stage=="dev");
    auto bin=load<int8_t>("../../HandLocalOp.bin",5571);
    vector<Program> bank(1);
    bank[0].load(bin.data());
    std::ifstream in("grid.txt");
    vector<Job> jobs;
    Job j{};
    while(in>>j.id>>j.model>>j.program>>j.kfee>>j.n>>j.m>>j.clone) {
        CHECK(j.id>=0 && j.id<37);
        CHECK(j.model>=0 && j.model<=Tissue);
        CHECK((j.model==Tissue && j.program==0) || (j.model<Tissue && j.program==-1));
        CHECK(j.clone?j.n==1:j.n==j.kfee);
        CHECK(j.m==2 || j.m==8 || j.m==24);
        jobs.push_back(j);
    }
    CHECK(in.eof() && !jobs.empty());
    CHECK(stage=="fresh" || jobs.size()==37);
    vector<vector<double>> tapes(25);
    for(int m:{2,8,24})tapes[m]=load<double>("../M"+to_string(m)+".bin",256*World::width(36*m+12,m==2?1:4));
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
            vector<Frame> f(256*job.length());
            vector<Book> b(256*(job.D()+job.B()));
            vector<double> s(256*job.D()*job.neurons());
            for(world=0;world<256;++world) {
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
    production(mode);
    return 0;
}
