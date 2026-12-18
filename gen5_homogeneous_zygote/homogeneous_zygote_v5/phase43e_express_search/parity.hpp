#pragma once
#include "trial.hpp"
#include "old30.hpp"
namespace demo42 {
// The legacy controller runs only here. The two read-only taps expose the
// pre-cut x+ and growth, so equality is not inferred from the final bill.
struct Parity {
    local::Tissue full;
    old30::Tissue small;
    local::Meter meter;
    old30::Meter old_meter;
    local::Network net;
    old30::Network old_net;
    int ticks,changed_contacts;
    Motor independent{};int independent_bill=0;
    void init(const local::Program& prog,U salt){
        old30::Program d;std::memcpy(d.q,prog.q,sizeof(d.q));
        net.load(prog);old_net.load(d);
        full.start(salt);small.start(salt);
        meter={};old_meter={};ticks=changed_contacts=0;
    }
    void compare(){
        EXACT("equiv.n",full.n,small.n);
        EXACT("equiv.inner",full.inner,small.inner);
        EXACT("equiv.outer",full.outer,small.outer);
        EXACT("equiv.rng",full.rng,small.rng);
        EXACT("equiv.frac",full.frac,small.frac);
        EXACT("equiv.geom",meter.geom,old_meter.geom);
        EXACT("equiv.maint",meter.maint,old_meter.maint);
        EXACT("equiv.split",meter.split,old_meter.split);
        EXACT("equiv.axon",meter.axon,old_meter.axon);
        EXACT("equiv.terminal",meter.terminal,old_meter.terminal);
        EXACT("equiv.exterior_ticks",meter.exterior,old_meter.exterior);
        EXACT("equiv.interior_ticks",meter.interior,old_meter.interior);
        EXACT("equiv.cell_ticks",meter.cells,old_meter.cells);
        EXACT("equiv.requests",meter.requests,old_meter.requests);
        for(int i=0;i<full.n;i++){
            diag42::here.cell=i;
            auto& a=full.z[i];auto& b=small.z[i];
            for(int d=0;d<2;d++){
                HARD_COMPARE("equiv.depth",a.rect.depth[d],<=,30);
                EXACT("equiv.lo",a.rect.lo[d],local::U128(b.rect.a[d])<<98);
                // Invert the unused upper interval. Never materialize 2^128.
                EXACT("equiv.hi",local::LAST-a.rect.hi[d],local::U128(old30::side_length-b.rect.b[d])<<98);
            }
            for(int k=0;k<8;k++)EXACT("equiv.postcut_x",a.x.v[k],b.x.v[k]);
            EXACT("equiv.first",full.first[i],small.first[i]);
            for(int j=full.first[i];j<full.first[i+1];j++){
                const auto& e=full.edges[j];const auto& f=small.edges[j];
                EXACT("equiv.side",e.side,f.side);
                EXACT("equiv.neighbor",e.other,f.other);
                EXACT("equiv.length",e.len,std::ldexp(double(f.len),-30));
                if(e.other>=0&&e.len!=a.rect.width((e.side&1)^1))changed_contacts++;
            }
        }
        diag42::here.cell=-1;
    }
    Motor run(const local::Vec* y,int stock,int flow,int cap,int& bill){
        const int n=full.n;
        local::Readout ra{};old30::Readout rb{};
        double ga[CAP],gb[CAP];local::Vec xa[CAP];old30::Vec xb[CAP],v[4];
        for(int q=0;q<4;q++)std::copy_n(y[q].v,8,v[q].v);
        const float e=local::clip(stock/41000.f-1.f),f=local::clip(flow/2048.f);
        int b=0;
        Motor u=full.update(net,y,e,f,stock,cap,false,bill,meter,&ra,ga,xa);
        Motor z=small.update(old_net,v,e,f,stock,cap,false,b,old_meter,&rb,gb,xb);
        independent=z;independent_bill=b;
        EXACT("equiv.bill",bill,b);
        for(int q=0;q<4;q++){
            EXACT("equiv.motor",u.lane[q],z.lane[q]);
            EXACT("equiv.A",ra.A[q],rb.A[q]);
        }
        for(int i=0;i<n;i++){
            diag42::here.cell=i;
            EXACT("equiv.G",ga[i],gb[i]);
            for(int k=0;k<8;k++)EXACT("equiv.x_plus",xa[i].v[k],xb[i].v[k]);
        }
        compare();ticks++;
        return u;
    }
};
struct EquivalenceReport {
    int samples=0,train_ticks=0,mixed=0,charged=0,old_limit=0,cuts=0,joint_ticks=0;
    int max_depth[2]={};
};
inline int corner_index(const local::Tissue& t,int corner){
    int ix=-1;
    for(int j=0;j<t.n;j++){
        auto& r=t.z[j].rect;
        if(!r.wall((corner&1)?0:2)||!r.wall((corner&2)?1:3))continue;
        EXACT("stress.unique_corner",ix,-1);ix=j;
    }
    HARD_COMPARE("stress.corner",ix,>=,0);return ix;
}
inline void chain_checks(EquivalenceReport& z){
    // The first hidden output is positive only in the marked corner.
    // The second gives that tile a strict x or y preference on squares.
    for(int preferred=0;preferred<2;preferred++)for(int corner=0;corner<4;corner++){
        diag42::identify(-2,preferred,corner,0);
        diag42::locate("synthetic-chain");
        Parity p{};local::Program a{};
        a.q[0]=16;a.q[22]=16;a.q[22+16+preferred]=16;a.q[22+21]=-16;
        a.q[176+9*9]=16;a.q[176+9*9+1]=16;
        // Nonzero drive with length-weighted neighboring signals.
        a.q[2*22+8]=8;a.q[176+8*9+2]=5;
        p.init(a,13+corner+preferred*4);
        local::Vec input[4]={};
        for(int q=0;q<4;q++)input[q].v[0]=.25f*(q+1);
        auto& t=p.full;auto& m=p.meter;
        L upkeep_sum=0,total_bill=0;
        for(int j=0;j<255;j++){
            diag42::here.tick=j;
            int at=corner_index(t,corner);
            EXACT("stress.n_pre",t.n,j+1);
            for(int i=0;i<t.n;i++){
                t.z[i].x.v[0]=float(i==at);
                if(j<=60)p.small.z[i].x.v[0]=float(i==at);
            }
            int bill=0;upkeep_sum+=t.n+9*t.outer+4*t.inner;
            if(j<60){
                p.run(input,BIRTH,0,256,bill);z.joint_ticks++;
            }else{
                if(j==60){
                    EXACT("legacy.first_blocked_n",p.small.n,61);
                    EXACT("legacy.width_x",p.small.z[at].rect.width(0),1);
                    EXACT("legacy.width_y",p.small.z[at].rect.width(1),1);
                    old30::Vec y[4]{};
                    for(int q=0;q<4;q++)y[q].v[0]=input[q].v[0];
                    int previous_bill=0;
                    p.small.update(p.old_net,y,0,0,BIRTH,256,false,previous_bill,p.old_meter);
                    EXACT("legacy.positive_geometry_limit",p.old_meter.geom,1);
                    EXACT("legacy.truncation",p.small.n,61);z.old_limit++;
                }
                t.update(p.net,input,0,0,BIRTH,256,false,bill,m);
            }
            total_bill+=bill;z.cuts++;
            EXACT("stress.n_post",t.n,j+2);
            EXACT("stress.geom",m.geom,0);
            EXACT("stress.maint",m.maint,upkeep_sum/2048);
            EXACT("stress.frac",t.frac,upkeep_sum%2048);
            EXACT("stress.split",m.split,L(j+1)*SPLIT);
            EXACT("stress.axon",m.axon,L(t.inner)*AXON);
            EXACT("stress.terminal",m.terminal,L(t.outer-4)*TERMINAL);
            EXACT("stress.rent",total_bill,m.maint+m.split+m.axon+m.terminal);
            auto& box=t.z[corner_index(t,corner)].rect;
            EXACT("stress.preferred",box.depth[preferred],(j+2)/2);
            EXACT("stress.opposite",box.depth[1-preferred],(j+1)/2);
            for(int d=0;d<2;d++){
                z.max_depth[d]=hi(z.max_depth[d],int(box.depth[d]));
                if(corner&(1<<d))EXACT("stress.hi",box.hi[d],local::LAST);
                else EXACT("stress.lo",box.lo[d],local::U128(0));
            }
        }
        HARD_COMPARE("stress.maintenance_charged",m.maint,>,0);
        HARD_COMPARE("stress.segmented_contacts",p.changed_contacts,>,0);
        z.mixed+=p.changed_contacts;
    }
    for(int d=0;d<2;d++)EXACT("stress.max_axis_bits",z.max_depth[d],128);
}


// Only the permitted preflight blocks are used. Run the legacy and exact
// geometry in parallel with independent bodies, pipes and physical ledgers.
inline void cap16_checks(EquivalenceReport& out){
    FILE* fp=std::fopen("samples.bin","rb");REQUIRE(fp);
    for(int c=0;c<6;c++){
        local::Program q;
        EXACT("samples.q",std::fread(&q,sizeof(q),1,fp),size_t(1));
        for(int w=0;w<12;w++){
            int ref[19]={};
            diag42::identify(46+c,c,w,0);diag42::locate("legacy-sample");
            Setup e{};Lagoon native{};
            e.init(w,285712640,285843712,16,native);
            int r=w%4,dose=(e.target+r/2+(r&1))%2?3:1;
            diag42::here.variant=(dose==1?2:5)+e.target;
            Closed4Arm src;src.init(e.src,e.born,e.perm_s,e.target,false);
            Parity p{};p.init(q,e.salt);
            int actual[19]={};
            for(int leg=0;leg<=1;leg++){
                diag42::locate(leg?"cap16.recipient":"cap16.guide");
                Transit pipe{};Lagoon s=leg?e.receptor.s:src.s;
                Transit mirror{};Lagoon old;duplicate(old,s);
                Animal& a=s.a[0];auto& b0=old.a[0];
                int length=leg?128:96;
                for(int t=0;t<length&&a.e;t++){
                    diag42::here.tick=t;
                    Sense field{};Patch film{};see(s,0,film,field);
                    const Sense& f=afferent(pipe,field,a,t);
                    Sense alt{};Patch film2{};see(old,0,film2,alt);
                    REQUIRE(eq(f,afferent(mirror,alt,b0,t)));
                    local::Vec y[4];
                    for(int i=0;i<4;i++)for(int j=0;j<8;j++)
                        y[i].v[j]=channel(f,(j+2*(j>=6))*64+16*i,nullptr)/4096.0f;
                    int bill=0;Motor m=p.run(y,a.e,a.flow,16,bill);
                    V u=efferent(pipe,thrust(m),a,t);
                    V other=efferent(mirror,thrust(p.independent),b0,t);
                    if(!leg){
                        int seg=t/32,b=dose==1?(seg?3:e.target):e.order[seg];
                        u=guide(centre(s,24),a.p,a.v,e.perm_s[b],t);
                        other=guide(centre(old,24),b0.p,b0.v,e.perm_s[b],t);
                    }
                    advance_closed(s,u,bill);advance_closed(old,other,p.independent_bill);
                    REQUIRE(eq(s,old));REQUIRE(eq(pipe,mirror));
                    EXACT("sample.four_costs",actual[15]+a.rent,p.meter.maint+p.meter.split+p.meter.axon+p.meter.terminal);
                    EXACT("sample.remainder",2048*p.meter.maint+p.full.frac,p.meter.cells+9*p.meter.exterior+4*p.meter.interior);
                    EXACT("sample.geom",p.meter.geom,0);
                }
                int i=leg?3:0;
                actual[i]=a.aliveTicks;actual[i+1]=a.e;
                actual[i+2]=a.income-a.loss-51*a.aliveTicks-a.motor-a.rent-a.hurt;
                actual[15]+=a.rent;
                ref[i]=b0.aliveTicks;ref[i+1]=b0.e;
                ref[i+2]=b0.income-b0.loss-51*b0.aliveTicks-b0.motor-b0.rent-b0.hurt;
                ref[15]+=b0.rent;
                if(!a.e)break;
            }
            auto& m=p.meter;
            actual[6]=pos(actual[4]-BIRTH);actual[7]=int(m.cells);
            actual[8]=int(m.exterior+m.interior);actual[9]=int(m.exterior);actual[10]=int(m.interior);
            actual[11]=int(m.maint);actual[12]=int(m.split);actual[13]=int(m.axon);actual[14]=int(m.terminal);
            actual[16]=int(m.geom);actual[17]=p.full.n;actual[18]=p.full.frac;
            auto& o=p.old_meter;
            ref[6]=pos(ref[4]-BIRTH);ref[7]=int(o.cells);
            ref[8]=int(o.exterior+o.interior);ref[9]=int(o.exterior);ref[10]=int(o.interior);
            ref[11]=int(o.maint);ref[12]=int(o.split);ref[13]=int(o.axon);ref[14]=int(o.terminal);
            ref[16]=int(o.geom);ref[17]=p.small.n;ref[18]=p.small.frac;
            for(int i=0;i<19;i++){
                diag42::here.cell=i;EXACT("sample.independent_ledger_field",actual[i],ref[i]);out.charged++;
            }
            out.samples++;out.train_ticks+=p.ticks;
        }
    }
    EXACT("samples.eof",std::fgetc(fp),EOF);std::fclose(fp);
}
} // namespace demo42
