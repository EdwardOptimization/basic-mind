#define CONTINUOUS
#include "arena.hpp"
#include <sys/stat.h>
#include <sys/resource.h>
#include <atomic>
namespace shortref {
#include "reference.hpp"
}
using std::vector;
constexpr int U=23,ND=876,NT=ND+U*50,NB=1+2*U,CAP=1200;
static_assert(EXTERNAL==CAP && sizeof(Reference)==6009*8);
static_assert(sizeof(shortref::Reference)==489*8 && sizeof(Record)==40);

struct Sequence {
    double query[U][480];
    double food[2][U];
};
static_assert(sizeof(Sequence)==482*U*sizeof(double));
struct Comparison {Job job;int condition,demo;};

// Clearing the external apparatus cannot spend or replenish energy or change the controller.
static void change(Episode& e, Book& b) {
    b.initial=e.body.E;
    if(e.body.E>0){
        e.body.reset();e.last=0;
    }
}
static void action(Episode& e,Book& b,int t,const Controller& ctl,int fee,
                   const double* input,int good,bool dark,Frame& out,int8_t& delivered) {
    CHECK(e.body.E>0);
    tick_id=t;
    auto& body=e.body;
    auto pub=body.see(input);
    if(t==0) {
        CHECK(pub.f==0 && pub.contact[0]==0 && pub.contact[1]==0);
        CHECK(e.last==0);
    }
    if(e.last)CHECK((pub.f>.5 && e.last==6)||(pub.f<-.5 && e.last==-7));
    else CHECK(std::abs(pub.f)<.5);
    delivered=e.last;
    b.accept(e.last);
    double drive=ctl.step(e.mind,pub);
    CHECK(std::isfinite(drive));
    double u=dark?0.:clip(drive);
    int contact=body.move(u);
    if(dark)CHECK(contact==0 && body.pos==0 && body.vel==0 && delivered==0);
    e.last=contact==0?0:contact==good?6:-7;
    b.settle(body,t,fee,u,e.last,contact!=0,!dark);
    out={drive,body.E};
}
static void part(Episode& e,Book& b,const Controller& ctl,int fee,const double* input,int good,
                 bool dark,Frame* out,int8_t* delivered) {
    change(e,b);
    int L=dark?2:48;
    for(int t=0;t<L && e.body.E>0;++t)
        action(e,b,t,ctl,fee,input+t*10,good,dark,out[t],delivered[t]);
    b.close(e.body,fee);
    if(dark)CHECK(b.positive==0 && b.negative==0 && b.K_neg==0 && b.K_pos==0);
    if(b.t_first16>=0)CHECK(b.K_all_first==b.K_neg_first+15);
    if(b.ticks>0){
        CHECK(b.unsent_pos==int(e.last>0));
        CHECK(b.unsent_neg==int(e.last<0));
    }
}
// Long records are append-only in the three authorized reference models.
// A nine-scalar checkpoint and the first count records of the final bank reconstruct all 6009 fields.
static void checkpoint(const Job& j,const Brain& brain,double* out,Record* archive,int& present) {
    if(j.model==Tissue) {
        std::memcpy(out,brain.tissue.x,80*j.n);
    } else {
        auto& a=brain.ref;
        CHECK(a.count>=present && a.count<=1106 && a.count<=CAP);
        CHECK(!std::memcmp(archive,a.memory,present*sizeof(Record)));
        for(int i=present;i<a.count;++i)archive[i]=a.memory[i];
        present=int(a.count);
        for(double w:a.W)*out++=w;
        *out++=a.first;*out++=a.r;*out++=a.avert;*out++=a.copied;*out++=a.count;
    }
}
static void history(const Comparison& task,const Controller& ctl,const World& w,const Sequence& test,
                    Frame* tape,Book* books,double* snaps,Record* archive,int8_t* feedback) {
    const Job& j=task.job;
    Episode e{};
    double initial_state[6009]{};
    educate(j,w,task.demo,ctl,e,tape,initial_state);
    books[0]=e.book;
    CHECK(e.body.E>0 && e.book.ticks==876);
    int count=0,dim=j.model==Tissue?10*j.n:9;
    checkpoint(j,e.mind,snaps,archive,count);
    CHECK(!std::memcmp(initial_state,snaps,dim*8));
    const double darkness[20]{};
    for(int i=0;i<U;++i) {
        query_id=i;
        int good=int(test.food[task.condition==1][i]);
        CHECK(good==1||good==-1);
        part(e,books[1+2*i],ctl,j.kfee,test.query[i],good,false,tape+ND+50*i,feedback+50*i);
        part(e,books[2+2*i],ctl,j.kfee,darkness,0,true,tape+ND+50*i+48,feedback+50*i+48);
        checkpoint(j,e.mind,snaps+dim*(i+1),archive,count);
    }
}
static void synthetic(){
    shortref::Reference small{};
    Reference large{};
    Frame frame{};
    int8_t delivered{};
    vector<int32_t> lengths;
    for(int model=0;model<7;++model){
        small={};large={};
        for(int i=0;i<1106;++i) {
            Public p{};
            p.ctx[(i/4)%2]=1;p.contact[i%2]=1;p.f=i%3==0?-1.:1.;
            p.s[1][i%4]=(i%5==0?-1.:1.);
            p.s[0][i%4]=-p.s[1][i%4];
            double long_drive=large.step(model,p);
            if(small.count<96) {
                double short_drive=small.step(model,p);
                CHECK(!std::memcmp(&short_drive,&long_drive,8));
                CHECK(!std::memcmp(&small,&large,sizeof(small)));
                for(int j=96;j<CAP;++j)CHECK(large.memory[j].context==0);
            }
        }
        if(model==CompRef||model==ReplayMem||model==SingleItemOnly)CHECK(large.count==1106);
        lengths.push_back(large.count);
    }
    output("equivalence.i32",lengths);
    Work work;
    Controller ctl{NoMem,Grid(1),nullptr,work};
    double light[10]{};light[8]=1.;
    double dark[10]{};
    vector<Book> evidence;
    for(int good:{-1,1}){
        Episode e{};
        Book b{},transition{};
        e.body.E=b.initial=32.;
        e.body.pos=8.;
        action(e,b,47,ctl,1,light,good,false,frame,delivered);
        b.close(e.body,1);
        CHECK(b.unsent_neg==(good<0) && b.unsent_pos==(good>0));
        double before=e.body.E;
        change(e,transition);
        action(e,transition,0,ctl,1,dark,0,true,frame,delivered);
        CHECK(delivered==0 && transition.K_pos==0 && transition.K_neg==0);
        CHECK(e.body.E==before+(-.20-.002));
        transition.close(e.body,1);
        evidence.push_back(b);
        evidence.push_back(transition);
    }
    Episode e{};
    Book b{},after{};
    e.body.E=b.initial=10.;
    e.body.pos=8.;e.body.vel=4.;
    action(e,b,19,ctl,1,light,-1,false,frame,delivered);
    CHECK(e.body.E>0 && e.last==-7);
    action(e,b,20,ctl,1,light,-1,false,frame,delivered);
    b.close(e.body,1);
    CHECK(delivered==-7 && e.body.E<0 && b.K_neg==1 && b.negative==2 && b.unsent_neg==1);
    auto dead=e;
    Frame zeros[2]{};int8_t empty[2]{};double black[20]{};
    part(e,after,ctl,1,black,0,true,zeros,empty);
    CHECK(after.ticks==0 && !empty[0] && !empty[1] && after.K_neg==0 && dead.last==e.last && !std::memcmp(&dead.body,&e.body,sizeof(Body))
          && !std::memcmp(&dead.book,&e.book,sizeof(Book)) && !std::memcmp(&dead.mind,&e.mind,sizeof(Brain)));
    evidence.push_back(b);
    evidence.push_back(after);
    output("edges.book",evidence);
    std::puts("B preflight PASS: original/long equality, 1106 writes, unsent boundaries and lethal tick delivery");
}

static void run(const string& stage) {
    if(stage=="fresh"){
        struct stat info{};
        CHECK(stat("../../RECHECK_LOCK.json",&info)==0 && (info.st_mode&0777)==0444);
        CHECK(stat("../../RESERVE.json",&info)==0 && (info.st_mode&0777)==0444);
        CHECK(stat("../START.json",&info)==0);
    } else CHECK(stage=="dev");
    auto bin=load<int8_t>("../../HandLocalOp.bin",5571);
    Program hand{};
    hand.load(bin.data());
    auto a=load<double>("../M24.bin",256*World::width(ND,4));
    auto seq=load<Sequence>("../sequence.bin",256);
    std::ifstream in("grid.txt");
    vector<Comparison> tasks;
    Comparison x{};
    auto& j=x.job;
    while(in>>j.id>>j.model>>j.program>>j.kfee>>j.n>>j.m>>j.clone>>x.condition>>x.demo){
        CHECK(j.id>=0 && j.id<28 && j.m==24);
        CHECK(j.model==Tissue || j.model==CompRef || j.model==ReplayMem || j.model==NoMem);
        CHECK(x.condition>=0 && x.condition<=3 && x.demo==max(0,x.condition-1));
        CHECK(j.n==(j.clone?1:j.kfee));
        tasks.push_back(x);
    }
    CHECK(in.eof() && !tasks.empty());
    CHECK(stage=="fresh"||tasks.size()==28);
    const double start=omp_get_wtime();
    for(const auto& item:tasks){
        const auto& job=item.job;
        int dim=job.model==Tissue?10*job.n:9;
        vector<Frame> trace(256*NT);
        vector<Book> ledger(256*NB);
        vector<double> state(256*24*dim);
        vector<Record> bank(job.model==Tissue?0:256*CAP);
        vector<int8_t> feedback(256*U*50);
        #pragma omp parallel
        {
            CHECK(omp_get_num_threads()==16);
            auto work=std::make_unique<Work>();
            Controller ctl{job.model,Grid(job.n),job.model==Tissue?&hand:nullptr,*work};
            slot=job.id;
            #pragma omp for schedule(static)
            for(int i=0;i<256;++i){
                world=i;
                World tape{ND,4,a.data()+World::width(ND,4)*i};
                history(item,ctl,tape,seq[i],trace.data()+i*NT,ledger.data()+i*NB,state.data()+i*24*dim,
                        bank.empty()?nullptr:bank.data()+i*CAP,feedback.data()+i*U*50);
            }
        }
        auto name="raw/"+std::to_string(job.id);
        output(name+".trace",trace);output(name+".book",ledger);output(name+".state",state);
        output(name+".delivery",feedback);
        if(!bank.empty())output(name+".records",bank);
    }
    std::printf("%s B %zu slices completed in %.3f s\n",stage.c_str(),tasks.size(),omp_get_wtime()-start);
}
int main(int argc,char** argv) {
    CHECK(argc==2 && getpriority(PRIO_PROCESS,0)==19);
    CHECK(omp_get_max_threads()==16 && !omp_get_dynamic());
    CHECK(std::getenv("CUDA_VISIBLE_DEVICES") && !*std::getenv("CUDA_VISIBLE_DEVICES"));
    string mode=argv[1];
    if(mode=="synthetic")synthetic();else run(mode);
}
