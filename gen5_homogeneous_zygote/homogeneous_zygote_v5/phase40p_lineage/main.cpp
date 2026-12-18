#include "preflight.hpp"
#include <sys/resource.h>
using namespace line40;
using std::string;
struct Results {
    Run run;
    std::vector<Individual> individuals;
    std::array<Snapshot,16> frames;
};
template<class T> void emit(FILE* stream,const T* data,size_t size){
    assert(std::fwrite(data,sizeof(T),size,stream)==size);
}
void production(Context c,int arm,const string& dir){
    std::vector<Results> output(12*128);
#pragma omp parallel for schedule(dynamic,1)
    for(int j=0;j<12*128;++j){
        auto x=make(c,arm,j/128,j%128);
        auto& d=x->d;
        while(d.world.clock<H && d.world.n)x->step();
        x->finish_run();
        auto& row=output[j];
        row.run=d.run;
        row.individuals.assign(d.life,d.life+d.run.total_born);
        std::copy_n(d.frames,16,row.frames.begin());
    }
    auto fp=[&](const string& s){
        FILE* f=std::fopen((dir+"/"+s+"."+std::to_string(arm)+".bin").c_str(),"wbx");assert(f);return f;};
    FILE *runs=fp("runs"),*people=fp("individuals"),*snaps=fp("snapshots");
    L ticks=0,lives=0;
    for(const auto& r:output){
        emit(runs,&r.run,1);emit(people,r.individuals.data(),r.individuals.size());emit(snaps,r.frames.data(),16);
        ticks+=r.run.total_aliveTicks;lives+=r.run.total_born;
    }
    for(auto p:{runs,people,snaps})assert(!std::fclose(p));
    std::printf("arm=%d runs=1536 lives=%lld live_steps=%lld\n",arm,(long long)lives,(long long)ticks);
    std::fflush(stdout);
}
int main(int argc,char** argv) {
    assert(argc==7);
    assert(std::getenv("CUDA_VISIBLE_DEVICES") && !*std::getenv("CUDA_VISIBLE_DEVICES"));
    assert(omp_get_max_threads()==16 && !omp_get_dynamic());
    rlimit st{}; assert(!getrlimit(RLIMIT_STACK,&st) && st.rlim_cur>=64*1024*1024);
    assert(getpriority(PRIO_PROCESS,0)==19);
#pragma omp parallel
    {assert(omp_get_num_threads()==16);}
    DNA genes[36],champs[12];
    FILE* f=std::fopen(argv[1],"rb");assert(f);
    assert(std::fread(genes,sizeof(DNA),36,f)==36 && std::fgetc(f)==EOF && !std::fclose(f));
    for(int i=0;i<12;i++)champs[i]=genes[3*i+2];
    int stage=std::stoi(argv[2]),base=std::stoi(argv[3]),nb=std::stoi(argv[4]);
    assert(stage==0||stage==1);
    Context c{{stage,base,nb},champs};
    string task=argv[5],dir=argv[6];
    if(task=="check"){assert(!stage);preflight(c,dir);}
    else {
        int arm=std::stoi(task); assert(arm>=0&&arm<6);
        production(c,arm,dir);
    }
}

