#include <sys/stat.h>
#include "preflight.hpp"
#include <sys/resource.h>
#include <omp.h>
#include <string>
namespace demo41 {
template<class T> void dump(const char* path,const std::vector<T>& data){
    FILE* f=std::fopen(path,"wbx");assert(f);
    assert(std::fwrite(data.data(),sizeof(T),data.size(),f)==data.size());
    assert(std::fclose(f)==0);
}
struct Job {int code,world,mask,first,sens;};
inline void stage(const DNA* dna,int source,int rec){
    FILE* f=std::fopen("grid.txt","r");assert(f);
    int code=0,mask=0,count=0,refs=0,last=-1;
    std::vector<Job> jobs;
    while(std::fscanf(f,"%d%d",&code,&mask)==2){
        assert(last<code&&code<40&&(mask==31||mask==227||mask==255));
        assert(code<36||mask==255);last=code;
        for(int w=0;w<128;w++){
            jobs.push_back({code,w,mask,count,refs});
            int n=__builtin_popcount(unsigned(mask));
            count+=n;
            if(code>=36)refs+=n;
        }
    }
    std::fclose(f);assert(refs==4096);
    const int total=count+128*6;
    std::vector<Run> runs(total);
    std::vector<Probe> probes(total*6);
    std::vector<Trace> trace(total);
    std::vector<Sensory> sensory(refs);
#pragma omp parallel
    {
        assert(omp_get_num_threads()==16);
        auto heap=std::make_unique<Work>();Work& w=*heap;
#pragma omp for schedule(dynamic,1)
        for(int ix=0;ix<int(jobs.size());ix++){
            const Job job=jobs[ix];
            int kind=job.code<36?Bio:job.code-35;
            const int cap=kind?16:(16<<(2*(job.code/12)));
            w.env.init(job.world,source,rec,cap,w.native);
            w.have_witness=false;
            w.birth.mem={};
            if(!kind){
                std::memset(&w.birth.p,0,sizeof(w.birth.p));
                germ(w.birth.p,birthkey(w.env.salt,0));
                assert(w.birth.p.n==1);
            }
            int id=job.first;
            for(int variant=0;variant<8;variant++)if(job.mask&(1<<variant)){
                Run& r=runs[id];
                metadata(r,w.env,id,job.code,variant);
                Trial tr{kind,cap,kind?nullptr:dna+r.gene_index,&w.env,false,{}};
                Output o{r,&probes[6*id],trace[id],kind?&sensory[job.sens+variant]:nullptr};
                demonstration(w,tr,o);
                recipient(w,tr,o);
                if(kind==CopyDemo&&variant>=2){
                    int gid=count+6*job.world+(variant-2);
                    geometry(w,tr,o,{runs[gid],&probes[6*gid],trace[gid],nullptr},gid);
                }
                id++;
            }
        }
    }
    dump("runs.bin",runs);dump("probes.bin",probes);dump("trace.bin",trace);dump("sensory.bin",sensory);
    std::printf("groups=%zu logical=%d geom=%d rows=%d\n",jobs.size(),count,128*6,total);
}
}
int main(int argc,char** argv){
    using namespace demo41;
    assert(argc==3||argc==5);
    assert(getpriority(PRIO_PROCESS,0)==19 && omp_get_max_threads()==16 && !omp_get_dynamic());
    assert(std::getenv("CUDA_VISIBLE_DEVICES")&&!*std::getenv("CUDA_VISIBLE_DEVICES"));
    rlimit rl{};assert(!getrlimit(RLIMIT_STACK,&rl)&&rl.rlim_cur>=64*1024*1024);
    DNA dna[36];
    FILE* f=std::fopen(argv[1],"rb");assert(f&&std::fread(dna,sizeof(dna),1,f)==1);
    assert(std::fgetc(f)==EOF);std::fclose(f);
    constexpr int limits[]={273,321,247,244,320,218,316,216,224,302,238,305};
    for(int i=0;i<12;i++)assert(lo(416,264+dna[3*i+2].x[6])==limits[i]);
    if(argc==3){assert(std::string(argv[2])=="preflight");preflight(dna);}
    else{
        int a=std::atoi(argv[3]),b=std::atoi(argv[4]);
        if(std::string(argv[2])=="dev")assert(a==510737280&&b==510770048);
        else{
            assert(std::string(argv[2])=="fresh");
            struct stat lock{};
            assert(!stat("../RECHECK_LOCK.json",&lock)&&S_ISREG(lock.st_mode)&&(lock.st_mode&0777)==0444);
        }
        stage(dna,a,b);
    }
}

