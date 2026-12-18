#pragma once
#ifdef CONTINUOUS
#include "reference_long.hpp"
constexpr int EXTERNAL=1200;
#else
#include "reference.hpp"
constexpr int EXTERNAL=96;
#endif
#include <fstream>
#include <cerrno>
using std::string;
template<class T> std::vector<T> load(const string& path,size_t n) {
    FILE* f=std::fopen(path.c_str(),"rb");
    CHECK(f!=nullptr);
    std::vector<T> out(n);
    CHECK(std::fread(out.data(),sizeof(T),n,f)==n);
    CHECK(std::fgetc(f)==EOF && std::feof(f) && !std::ferror(f));
    CHECK(std::fclose(f)==0);
    return out;
}
template<class T> void output(const string& path,const std::vector<T>& x) {
    FILE* f=std::fopen(path.c_str(),"wbx");
    CHECK(f!=nullptr);
    CHECK(std::fwrite(x.data(),sizeof(T),x.size(),f)==x.size());
    CHECK(std::fclose(f)==0);
}
struct World {
    int T,Q;
    const double* shape;
    const double* target(int d) const {return shape+22*T+d*T;}
    const double* demo(int d) const {return shape+(d>=3?11*T:0);}
    const double* query(int j) const {return shape+27*T+j*48*10;}
    int side(int j,int s) const {
        int v=int(shape[27*T+(Q+1)*48*10+(s==0)*(Q+1)+j]);
        CHECK(std::abs(v)==1);
        return s<0?-v:v;
    }
    static int width(int T,int Q){return 27*T+482*(Q+1);}
};
struct Job {
    int id,model,program,kfee,n,m,clone;
    int T() const {return 36*m+12;}
    int Q() const {return m==2?1:4;}
    int D() const {return clone?1:5;}
    int B() const {return clone?Q():1+Q()*7;}
    int length() const {return D()*T()+B()*48;}
    int neurons() const {return model==Tissue?n*10:9+EXTERNAL*5;}
};
struct Body {
    double pos=0,vel=0,E=0,prev=0;
    void reset() {pos=vel=prev=0;}
    Public see(const double* fields) const {
        Public pub;
        std::memcpy(pub.s,fields,64);
        std::memcpy(pub.ctx,fields+8,16);
        pub.contact[0]=pos<=-7;
        pub.contact[1]=pos>=7;
        pub.e=clip(E/1000.-1.);
        pub.f=clip(prev/6.);
        return pub;
    }
    int move(double u) {
        vel=.75*vel+u;
        pos=clip(pos+vel,10.);
        return (pos>=7)-(pos<=-7);
    }
};
struct Frame {double drive,energy;};
static_assert(sizeof(Frame)==16 && sizeof(Public)==14*8 && sizeof(Reference)==(9+EXTERNAL*5)*8);
struct Book {
    double initial=0,end=0,ticks=0,positive=0,negative=0,late_poison=0,
        first=-1,choice=0,t_first16=-1,K_all_first=-1,K_neg_first=-1,K_pos=0,K_neg=0,
        unsent_pos=0,unsent_neg=0,contacts=0,chem_contacts=0,base=0,maintenance=0,
        motion=0,net=0,position=0,velocity=0,pre_equal=0,residual=0;
    void accept(int prev) {
        K_pos+=prev>0;
        K_neg+=prev<0;
    }
    void settle(Body& body,int t,int fee,double u,int chem,bool hit,bool test) {
        CHECK(std::abs(u)<=1. && body.E>0 && (chem==6||chem==-7||chem==0));
        const double cost=.20*std::abs(u);
        body.prev=chem-.20-cost-.002*fee;
        body.E+=body.prev;
        CHECK(std::isfinite(body.E));
        ++ticks;
        if(hit)++contacts;
        if(chem)++chem_contacts;
        if(test && first<0 && hit) {first=t;choice=chem>0?1:-1;}
        positive+=chem>0;
        negative+=chem<0;
        if(test && t>=32 && chem<0)++late_poison;
        if(test && positive==16 && t_first16<0){
            t_first16=t;K_all_first=K_neg+K_pos;K_neg_first=K_neg;
            CHECK(K_pos==15);
        }
        motion+=cost;
    }
    void close(const Body& body,int fee) {
        end=body.E;
        position=body.pos;
        velocity=body.vel;
        base=ticks*.20;
        maintenance=ticks*(.002*fee);
        net=end-initial;
        residual=net-(6.*positive-7.*negative-base-maintenance-motion);
        unsent_pos=positive-K_pos;
        unsent_neg=negative-K_neg;
        CHECK(unsent_pos>=0 && unsent_neg>=0 && unsent_pos+unsent_neg<=1);
        CHECK(chem_contacts==positive+negative);
        CHECK(std::abs(residual)<1e-8);
    }
};
static_assert(sizeof(Book)==25*sizeof(double));
static_assert(sizeof(Brain)==sizeof(Reference)+36*80);
struct Episode {
    Body body{};
    Brain mind{};
    Book book{};
    int last=0;
    void start(const Brain& snap,double e) {mind=snap;book.initial=body.E=e;}
};
static inline double pd(const Body& a,int t,double target) {
    return t>=9&&t<=14?clip(.5*(8.*target-a.pos)-.3*a.vel):clip(-.5*a.pos-.5*a.vel);
}
static void educate(const Job& j,const World& w,int d,const Controller& ctl,
                    Episode& e,Frame* frames,double* saved) {
    query_id=-1;
    demo_id=d;
    double init=1000.-.5*(j.kfee-1);
    e.body.E=e.book.initial=init;
    const double *fields=w.demo(d),*truth=w.target(d);
    Body& a=e.body;
    bool reached=false,bitten=false;
    for(int t=0;t<w.T && a.E>0;++t) {
        tick_id=t;
        int b=t%18;
        if(b==0 || b==16) {
            CHECK(e.last==0);
            a.reset();
            reached=bitten=false;
        }
        const double *p=fields+t*11;
        bool light=p[10]!=0;
        CHECK((p[8]+p[9])==double(light));
        int label=int(truth[t]);
        CHECK(!light ? label==0 : (d==1?label==0:std::abs(label)==1));
        auto in=a.see(p);
        e.book.accept(e.last);
        if(e.last)CHECK(b==13 && (in.contact[0]+in.contact[1])==1 && std::abs(in.f)>.5);
        else CHECK(std::abs(in.f)<=.25);
        double drive=ctl.step(e.mind,in);
        CHECK(std::isfinite(drive));
        double u=light?pd(a,b,p[10]):0.;
        int side=a.move(u);
        bool contact=(side && light && !reached);
        if(contact) {
            CHECK(b==12 && side==p[10]);
            reached=true;
        }
        e.last=0;
        if(side && light && !bitten && label) {
            CHECK(b==12);
            e.last=side==label?6:-7;
            bitten=true;
        }
        e.book.settle(a,t,j.kfee,u,e.last,contact,false);
        frames[t]={drive,a.E};
    }
    e.book.close(a,j.kfee);
    if(a.E>0) {
        CHECK(e.book.ticks==w.T);
        CHECK(e.book.contacts==(d<3?j.m+1:2*j.m));
        CHECK(e.book.chem_contacts==(d==1?0:e.book.contacts));
    }
    if(d==1 && j.model!=Tissue) {
        Reference clean{};
        CHECK(!std::memcmp(&clean,&e.mind.ref,sizeof(clean)));
    }
    if(j.model==Tissue) {
        std::memcpy(saved,e.mind.tissue.x,80*j.n);
    } else {
        const auto& a0=e.mind.ref;
        for(int k=0;k<4;++k)*saved++=a0.W[k];
        *saved++=a0.first;*saved++=a0.r;*saved++=a0.avert;*saved++=a0.copied;*saved++=a0.count;
        for(auto& v:a0.memory){
            for(double x:v.w)*saved++=x;
            *saved++=v.context;
        }
    }
}
struct Before {
    Public pub;
    double drive,u;
    int64_t side;
};
static void test(const Job& j,const World& w,const Controller& ctl,const Episode& taught,
                 int q,int sign,bool pair,Book* ledger,Frame* dest) {
    query_id=q;
    Episode branch[2]{};
    int count=pair?2:1;
    int right[2]={w.side(q,sign),-w.side(q,sign)};
    for(int l=0;l<count;++l)branch[l].start(taught.mind,taught.body.E);
    const double *s=w.query(q);
    bool together=pair;
    for(int t=0;t<48;++t) {
        tick_id=t;
        Before prior[2]{};
        if(together)CHECK((branch[0].body.E>0)==(branch[1].body.E>0));
        for(int l=0;l<count;++l) {
            auto& e=branch[l];
            if(e.body.E<=0)continue;
            if(together && l==0)CHECK(!std::memcmp(&branch[0].body,&branch[1].body,sizeof(Body)));
            auto& z=prior[l];
            e.book.accept(e.last);
            z.pub=e.body.see(s+t*10);
            z.drive=ctl.step(e.mind,z.pub);
            CHECK(std::isfinite(z.drive));
            z.u=clip(z.drive);
            z.side=e.body.move(z.u);
        }
        if(together && branch[0].body.E>0) {
            CHECK(!std::memcmp(prior,prior+1,sizeof(Before)));
            CHECK(!std::memcmp(&branch[0].body,&branch[1].body,sizeof(Body)));
            CHECK(!std::memcmp(&branch[0].mind,&branch[1].mind,sizeof(Brain)));
            for(auto& b:branch)++b.book.pre_equal;
            if(prior[0].side)together=false;
        }
        for(int l=0;l<count;++l) {
            auto& e=branch[l];
            if(e.body.E<=0)continue;
            auto& z=prior[l];
            e.last=!z.side?0:z.side==right[l]?6:-7;
            e.book.settle(e.body,t,j.kfee,z.u,e.last,z.side,true);
            dest[l*48+t]={z.drive,e.body.E};
        }
    }
    for(int l=0;l<count;++l) {
        auto& b=branch[l].book;
        b.close(branch[l].body,j.kfee);
        if(pair)CHECK(b.pre_equal==(b.first>=0?b.first+1:b.ticks));
        ledger[l]=b;
    }
}
static void simulate(const Job& job,const World& w,const Controller& ctl,Frame* f,Book* books,double* saved) {
    int p=0;
    for(int d=0;d<job.D();++d) {
        Episode e{};
        educate(job,w,d,ctl,e,f+d*w.T,saved+d*job.neurons());
        books[d]=e.book;
        auto run=[&](int q,int s,bool pair) {
            CHECK(p+int(pair)<job.B());
            test(job,w,ctl,e,q,s,pair,books+job.D()+p,f+job.D()*w.T+48*p);
            p+=pair?2:1;
        };
        if(!job.clone && d==0)run(0,1,false);
        for(int q=1;q<=w.Q;++q)run(q,d==4?0:1,!job.clone && d<2);
    }
    CHECK(p==job.B());
}
