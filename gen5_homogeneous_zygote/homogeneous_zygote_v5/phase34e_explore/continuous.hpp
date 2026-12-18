#pragma once
// Separate streams, only for Solo Intact. Death stops the animal, not the tide.
struct LifeTick {
    uint16_t take[S];
    uint8_t step,entered,after,basin;
    int energy,rent,motor,hurt;
};
struct WaterTick {
    int pre_water[10]; // 6 vents in species order, then 4 outlets by basin id
    int water,store,vent,drain,pool;
};
struct Tape {
    L pkg,cap,island,w,seed,birth_basin;
    LifeTick life[T];
    WaterTick tide[T];
};
struct Branch {
    L h,t_sign,basin256,e256,e768;
    L inc256,loss256,steps256,motor256,rent256,hurt256;
    L income_late,loss_late,steps_late,motor_late,rent_late,hurt_late;
    L y,z_late,clip;
};
struct Continuous {
    L pkg,cap,island,w,seed;
    Branch b[4]; // ++ +- -+ --
    L both,same,two_u_cont256,two_u_zlate,two_u_all,two_z_all;
    Output native; // all columns of the shared ++ arm
};
static_assert(sizeof(LifeTick)==32&&sizeof(WaterTick)==60);
static_assert(sizeof(Tape)==TAPE_BYTES && sizeof(Continuous)==CF_BYTES);
struct Stream {
    Pool p;Lagoon s;Transit pipe;
    void clone(const Pool& src,const Lagoon& site,const Transit& d){
        std::memcpy(&p,&src,sizeof p);
        std::memcpy(&s,&site,sizeof s);
        std::memcpy(&pipe,&d,sizeof pipe);
        assert(!std::memcmp(&src,&p,sizeof p)&&!std::memcmp(&s,&site,sizeof s));
        assert(!std::memcmp(&site.a[0],&s.a[0],sizeof(Animal)));
        assert(!std::memcmp(&pipe,&d,sizeof pipe));
    }
    void segment(const Trial& task,int first,int last,const int* native,int sign){
        assert(s.clock==first&&task.cut==Intact&&s.n==1);
        for(int k=0;k<S;k++){
            assert(ab(native[k])==1);s.eps[k]=sign*native[k];
        }
        Patch film{};
        for(int t=first;t<last;t++){
            auto& a=s.a[0];
            int fee=0;V u{};int energy=a.e,absorbed0=a.absorbed;
            if(energy){
                Sense f;see(s,0,film,f);
                Motor m=tick(p,task.gene,afferent(pipe,f,a,t),a.flow,a.e,task.cap,Intact,fee);
                u=efferent(pipe,thrust(m),a,t);
            }
            advance(s,&u,&fee);
            assert(s.clock==t+1);
            assert(energy||(!a.e&&a.absorbed==absorbed0));
            assert(a.absorbed==a.income+a.loss);
            assert(a.e==pos(BIRTH+a.income-a.loss-BASE*a.aliveTicks-a.motor-a.rent-a.hurt));
        }
    }
};
struct Forks {Stream minus,run;};
static inline void open_branch(Branch& b,const Lagoon& s,int h,int sign){
    const Animal& a=s.a[0];
    assert(s.clock==256);
    b=Branch{h,sign,boxof(s,a.p),a.e,0,a.income,a.loss,a.aliveTicks,a.motor,a.rent,a.hurt};
}
static inline void close_branch(Branch& b,const Lagoon& s){
    const Animal& a=s.a[0];
    b.e768=a.e;
    b.income_late=a.income-b.inc256;b.loss_late=a.loss-b.loss256;
    b.steps_late=a.aliveTicks-b.steps256;b.hurt_late=a.hurt-b.hurt256;
    b.motor_late=a.motor-b.motor256;b.rent_late=a.rent-b.rent256;
    b.y=b.e768-b.e256;
    b.z_late=b.income_late-b.loss_late-51*b.steps_late-b.motor_late-b.rent_late-b.hurt_late;
    b.clip=std::max<L>(0,-(b.e256+b.z_late));
    assert(s.clock==T && b.y==b.z_late+b.clip);
    if(!b.e256)assert(!a.e&&!b.steps_late&&!b.income_late&&!b.loss_late&&!b.rent_late&&!b.motor_late&&!b.hurt_late);
    int draw=0;for(auto x:s.extracted)draw+=x;
    assert(draw==a.absorbed);
}
static void forks_at_256(const Trial& task,const Pool& p,const Lagoon& s,const Transit& pipe,Forks& tmp,Continuous& r){
    assert(s.clock==256&&tmp.minus.s.clock==256);
    open_branch(r.b[0],s,1,1);
    // ++ continues in the main Solo loop, with the original Pool and transit.
    for(int j=1;j<=3;j++){
        const bool plus=j==1;
        if(plus)tmp.run.clone(p,s,pipe);
        else tmp.run.clone(tmp.minus.p,tmp.minus.s,tmp.minus.pipe);
        auto& b=r.b[j];
        open_branch(b,tmp.run.s,plus?1:-1,(j&1)?-1:1);
        for(int k=0;k<S;k++)assert(tmp.run.s.eps[k]==b.h*s.eps[k]);
        tmp.run.segment(task,256,T,s.eps,int(b.t_sign));
        close_branch(b,tmp.run.s);
    }
}
static void contrast(Continuous& r,const Lagoon& final_scene,const Output& o){
    auto& b=r.b;close_branch(b[0],final_scene);
    r.both=b[0].e256>0&&b[2].e256>0;
    r.same=r.both&&b[0].basin256==b[2].basin256;
    r.two_u_all=b[0].y-b[1].y-b[2].y+b[3].y;
    r.two_z_all=b[0].z_late-b[1].z_late-b[2].z_late+b[3].z_late;
    r.two_u_cont256=r.both*r.two_u_all;r.two_u_zlate=r.both*r.two_z_all;
    assert(r.two_u_all-r.two_z_all==b[0].clip-b[1].clip-b[2].clip+b[3].clip);
    r.native=o;
    assert(!std::memcmp(&r.native,&o,sizeof o));
    assert(b[0].e768==o.a[final_e]&&b[0].e256==o.a[blockE+7]);
}
