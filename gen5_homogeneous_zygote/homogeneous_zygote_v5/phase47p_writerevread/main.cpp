#include <sys/stat.h>
#include <omp.h>

#include "preflight.hpp"
#include <sys/resource.h>
#include <omp.h>
#include <string>
namespace demo42 {
template<class T> void dump(const char* path,const std::vector<T>& data){
    FILE* f=std::fopen(path,"wbx");REQUIRE(f);
    REQUIRE(std::fwrite(data.data(),sizeof(T),data.size(),f)==data.size());
    REQUIRE(std::fclose(f)==0);
}
struct Job {int code,world,mask,first,sens;};
inline void stage(const DNA* dna,int source,int rec,bool guided){
    local::Network net[6][6];
    constexpr const char* files[]={"../../../phase44e_grad_diag/train/Grad-Aux/init_genes.bin",
        "../../../phase43e_express_search/train/final_genes.bin","../../build/Constructed-1Cell.bin","../../build/Constructed-Grow.bin",
        "../../../phase44e_grad_diag/train/Grad-Aux/final_genes.bin","../../../phase44e_grad_diag/train/Grad-Aux-1Cell/final_genes.bin"};
    for(int i=0;i<6;i++){
        FILE* p=std::fopen(files[i],"rb");REQUIRE(p);
        for(int j=0;j<((i==2||i==3)?1:6);j++){
            local::Program a;REQUIRE(std::fread(&a,sizeof(a),1,p)==1);net[i][j].load(a);
        }
        REQUIRE(std::fgetc(p)==EOF);std::fclose(p);
    }
    FILE* f=std::fopen("grid.txt","r");REQUIRE(f);
    int code=0,mask=0,count=0,refs=0,last=-1;
    std::vector<Job> jobs;
    while(std::fscanf(f,"%d%d",&code,&mask)==2){
        {REQUIRE(last<code);REQUIRE(code<94);REQUIRE(mask==(guided?4095:31));}
        last=code;
        for(int w=0;w<128;w++){
            jobs.push_back({code,w,mask,count,refs});
            int n=__builtin_popcount(unsigned(mask));
            count+=n;
            if(code<6)refs+=n;
        }
    }
    std::fclose(f);REQUIRE(refs==(guided?9216:3840));
    const int total=count+(guided?0:384);
    std::vector<Run> runs(total);
    std::vector<Timing> timings(jobs.size());
    std::vector<Probe> probes(total*(guided?3:6));
    std::vector<Trace> trace(total);
    std::vector<Sensory> sensory(refs);
    std::vector<Tape47> tapes(guided?jobs.size():0);
#pragma omp parallel
    {
        diag42::here.phase=source==287260032?"dev":"fresh";
        REQUIRE(omp_get_num_threads()==16);
        auto heap=std::make_unique<Work[]>(guided?4:1);Work& w=heap[0];
        std::unique_ptr<DemoSave47> save;if(guided)save=std::make_unique<DemoSave47>();
#pragma omp for schedule(dynamic,1)
        for(int ix=0;ix<int(jobs.size());ix++){
            const Job job=jobs[ix];
            double start=omp_get_wtime();
            int kind=controller(job.code);
            const int cap=hi(16,capacity(job.code));
            diag42::identify(job.code,cluster_index(job.code),job.world,-1);
            w.env.init(job.world,source,rec,cap,w.native);
            w.have_witness=false;
            if(kind>=Trained)w.birth.tissue.start(w.env.salt);
            w.birth.mem={};
            if(!kind){
                std::memset(&w.birth.p,0,sizeof(w.birth.p));
                germ(w.birth.p,birthkey(w.env.salt,0));
                REQUIRE(w.birth.p.n==1);
            }
            int id=job.first;
            if(guided){
                Trial tr{kind,cap,kind?nullptr:dna+3*cluster_index(job.code)+2,&w.env,false,{}};
                if(kind>=Trained){tr.cap=capacity(job.code);tr.net=&net[kind-Trained][cluster_index(job.code)];}
                for(int history:{0,1,2}){
                    guided_group(heap.get(),tr,runs.data()+id,probes.data()+3*id,trace.data()+id,
                        job.code<6?sensory.data()+job.sens+history*4:nullptr,id,job.code,history,*save,tapes[ix]);
                    id+=4;
                }
            }else for(int variant=0;variant<5;variant++)if(job.mask&(1<<variant)){
                Run& r=runs[id];
                metadata(r,w.env,id,job.code,variant);
                Trial tr{kind,cap,kind?nullptr:dna+r.gene_index,&w.env,false,{}};
                if(kind>=Trained){tr.cap=r.cap;tr.net=&net[kind-Trained][r.cluster];}
                Output o{r,&probes[6*id],trace[id],(job.code<6)?&sensory[job.sens+variant]:nullptr};
                demonstration(w,tr,o);
                recipient(w,tr,o);
                if(kind==CopyDemo&&variant>=2){
                    int gid=count+3*job.world+(variant-2);
                    geometry(w,tr,o,{runs[gid],&probes[6*gid],trace[gid],nullptr},gid);
                }
                id++;
            }
            timings[ix]={job.code,job.world,L(start*1e9),L((omp_get_wtime()-start)*1e9)};
        }
    }
    if(guided){
        FILE* frames=std::fopen("frames.bin","wbx");
        FILE* nodes=std::fopen("nodes.bin","wbx");
        FILE* edges=std::fopen("links.bin","wbx");
        FILE* tiles=std::fopen("tiles.bin","wbx");
        REQUIRE(frames&&nodes&&edges&&tiles);
        L ns=0,es=0,ts=0;
        auto append=[](FILE* file,const auto& v){
            if(!v.empty())REQUIRE(std::fwrite(v.data(),sizeof(v[0]),v.size(),file)==v.size());
        };
        for(size_t ix=0;ix<jobs.size();ix++){
            auto& tape=tapes[ix];int kind=controller(jobs[ix].code);
            for(auto& h:tape.f)if(h.alive&&h.n>0){
                if(kind==Bio){h.offset+=ns;h.link_start+=es;}
                else h.offset+=ts;
            }
            REQUIRE(std::fwrite(tape.f,sizeof(Frame47),48,frames)==48);
            append(nodes,tape.nodes);append(edges,tape.links);append(tiles,tape.tiles);
            ns+=tape.nodes.size();es+=tape.links.size();ts+=tape.tiles.size();
        }
        for(FILE* fd:{frames,nodes,edges,tiles})REQUIRE(std::fclose(fd)==0);
    }
    dump("timings.bin",timings);
    dump("runs.bin",runs);dump("probes.bin",probes);dump("trace.bin",trace);dump("sensory.bin",sensory);
    std::printf("groups=%zu logical=%d geom=%d rows=%d\n",jobs.size(),count,total-count,total);
}
}
int main(int argc,char** argv){
    using namespace demo42;
    REQUIRE(argc==3||argc==6);
    {REQUIRE(getpriority(PRIO_PROCESS,0)==19);REQUIRE(omp_get_max_threads()==16);REQUIRE(!omp_get_dynamic());}
    {REQUIRE(std::getenv("CUDA_VISIBLE_DEVICES"));REQUIRE(!*std::getenv("CUDA_VISIBLE_DEVICES"));}
    rlimit rl{};{REQUIRE(!getrlimit(RLIMIT_STACK,&rl));REQUIRE(rl.rlim_cur>=64*1024*1024);}
    DNA dna[36];
    FILE* f=std::fopen(argv[1],"rb");{REQUIRE(f);REQUIRE(std::fread(dna,sizeof(dna),1,f)==1);}
    REQUIRE(std::fgetc(f)==EOF);std::fclose(f);
    constexpr int limits[]={273,321,247,244,320,218,316,216,224,302,238,305};
    for(int i=0;i<12;i++)REQUIRE(lo(416,264+dna[3*i+2].x[6])==limits[i]);
    if(argc==3){
        REQUIRE(std::string(argv[2])=="preflight");
        diag42::here.phase="preflight";

        preflight(dna);
    }
    else{
        int a=std::atoi(argv[3]),b=std::atoi(argv[4]);
        if(std::string(argv[2])=="dev"){REQUIRE(a==287260032);REQUIRE(b==287264128);}
        else{
            REQUIRE(std::string(argv[2])=="fresh");
            REQUIRE(a==287268224);REQUIRE(b==287272320);
            struct stat lock{};
            {REQUIRE(!stat("../../RECHECK_LOCK.json",&lock));REQUIRE(S_ISREG(lock.st_mode));REQUIRE((lock.st_mode&0777)==0444);}
        }
        REQUIRE(std::string(argv[5])=="A"||std::string(argv[5])=="B");
        diag42::here.phase=argv[2];stage(dna,a,b,std::string(argv[5])=="A");
    }
}
