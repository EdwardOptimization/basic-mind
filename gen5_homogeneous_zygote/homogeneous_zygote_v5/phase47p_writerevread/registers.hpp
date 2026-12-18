#pragma once
#include "trial.hpp"
namespace demo42 {
// Only effective fields enter the canonical tape. No C++ padding, dead
// cells or inactive edge slots enter an equality comparison.
inline Node47 node47(const Cell& c){
    Node47 z{};
    for(int k=0;k<4;k++){
        z.quad[k]=c.quad[k];z.s[k]=c.s[k];z.ac[k]=c.ac[k];z.mus[k]=c.mus[k];
        z.alpha[k]=c.alpha[k];z.carry[k]=c.carry[k];z.charge[k]=c.charge[k];
        z.axial[k]=c.axial[k];z.recent[k]=c.recent[k];z.pre[k]=c.pre[k];
    }
    z.na=c.na;z.degree=c.degree;z.no=c.no;z.oscillator=int32_t(c.oscillator);
    if(c.na)z.aff_src=c.aff.src;
    if(c.no)z.out_src=c.out.src;
    REQUIRE(c.degree>=0&&c.degree<=FAN);
    for(int j=0;j<c.degree;j++)z.in_src[j]=c.in[j].src;
    z.flow_ema=c.flow_ema;z.activity=c.activity;z.dend=c.dend;z.noise=c.noise;
    z.synthesis=c.synthesis;z.net=c.net;z.refractory=c.refractory;
    return z;
}
inline Link47 link47(const Edge& e){
    Link47 z{};
    for(int i=0;i<16;i++){
        z.weight[i]=e.weight[i];z.elig[i]=e.elig[i];
        z.rem[i]=e.rem[i];z.phase_rem[i]=e.phase_rem[i];
    }
    return z;
}
static_assert(sizeof(Link47)==sizeof(Edge)-sizeof(I));
inline Tile47 tile47(const local::Tile& c){
    Tile47 z{};
    for(int a=0;a<2;a++){
        z.lo128[2*a]=uint64_t(c.rect.lo[a]);z.lo128[2*a+1]=uint64_t(c.rect.lo[a]>>64);
        z.depths|=uint64_t(c.rect.depth[a])<<(8*a);
    }
    std::memcpy(z.packed_x,c.x.v,32);return z;
}
inline void pool_header(Frame47& h,const Pool& p){
    h.n=p.n;h.rng=p.rng;h.frac=p.frac;
    L z[]={p.muscular,p.sensory,p.divisions,p.deaths,p.bonded,p.pruned,p.created,p.lost,p.recycled};
    std::copy(z,z+9,h.counts);
    for(int q=0;q<4;q++)h.copy[q]=p.copy.lane[q];
}
inline void ledger_topology(const Pool& p){
    int motor=0,edges=0,hooks=0;U sense=0;
    for(int i=0;i<p.n;i++){
        const auto& c=p.z[i];motor+=c.no>0;hooks+=c.na+c.no;
        if(c.na){U b=1u<<slot(c.aff.src);REQUIRE(!(sense&b));sense|=b;}
        for(int j=0;j<c.degree;j++){
            int src=c.in[j].src;
            REQUIRE(0<=src&&src<p.n&&src!=i);
            edges++;
        }
    }
    EXACT("topology.motor",motor,p.muscular);EXACT("topology.sense",sense,p.sensory);
    EXACT("topology.hooks",hooks,peripheral(p));EXACT("topology.edges",edges,p.bonded-p.pruned);
    EXACT("topology.n",p.n,1+p.divisions-p.deaths);
    EXACT("topology.maintenance",upkeep(p),p.frac+p.n+hooks+4*edges);
}
// Save first observable difference after a completed guided step.
// State classes refer to matching active topology. Public transient
// activity is archived separately from the persistent bands and axis.
struct Difference47 {bool topology,dynamic,weight,elig,other;
    bool any()const{return topology||dynamic||weight||elig||other;}
};
inline Difference47 compare_agents(const Agent& a,const Agent& b,int kind){
    Difference47 d{};
    if(kind==Bio){
        auto& x=a.p;auto& y=b.p;
        if(x.n!=y.n){d.topology=true;return d;}
        d.other=!eq(x.copy,y.copy);
        for(int i=0;i<x.n;i++){
            auto& c=x.z[i];auto& g=y.z[i];
            const Node47 u=node47(c),v=node47(g);
            if(std::memcmp(&u,&v,offsetof(Node47,s))){d.topology=true;return d;}
            d.dynamic|=std::memcmp(u.s,v.s,offsetof(Node47,alpha)-offsetof(Node47,s))!=0;
            d.other|=std::memcmp(u.alpha,v.alpha,sizeof(u)-offsetof(Node47,alpha))!=0;
            auto inspect_edge=[&](const Edge& e,const Edge& f){
                d.weight|=!eq(e.weight,f.weight);d.elig|=!eq(e.elig,f.elig);
                d.other|=!eq(e.rem,f.rem)||!eq(e.phase_rem,f.phase_rem);
            };
            if(c.na)inspect_edge(c.aff,g.aff);
            if(c.no)inspect_edge(c.out,g.out);
            for(int j=0;j<c.degree;j++)inspect_edge(c.in[j],g.in[j]);
        }
    }else if(kind>=Trained){
        auto& x=a.tissue;auto& y=b.tissue;
        if(x.n!=y.n){d.topology=true;return d;}
        for(int i=0;i<x.n;i++){
            if(!x.z[i].rect.same(y.z[i].rect)){d.topology=true;return d;}
            d.dynamic|=!eq(x.z[i].x,y.z[i].x);
        }
    }else d.dynamic=!eq(a.mem.value,b.mem.value)||!eq(a.mem.axis,b.mem.axis);
    return d;
}
inline void first_change47(Run& a,Run& b,const Agent& left,const Agent& right,int kind,int t){
    Difference47 d=compare_agents(left,right,kind);
    bool marks[]={d.topology,!d.topology&&d.dynamic,!d.topology&&d.weight,!d.topology&&d.elig,!d.topology&&d.other,d.any()};
    for(int j=0;j<6;j++)if(marks[j]&&a.first_change[j]<0)a.first_change[j]=b.first_change[j]=t;
}
inline void reset_synapses(Pool& p){
    ledger_topology(p);
    p.copy={};
    for(int i=0;i<p.n;i++){
        Cell& c=p.z[i];Cell z{};
        for(int j=0;j<4;j++)z.quad[j]=c.quad[j];
        z.oscillator=c.oscillator;z.na=c.na;z.degree=c.degree;z.no=c.no;
        z.flow_ema=-32*BASE;
        if(z.na){z.aff.src=c.aff.src;appose(z.aff,z.quad,nullptr);}
        for(int j=0;j<c.degree;j++){
            z.in[j].src=c.in[j].src;
            sprout(z.in[j],z,p.z[z.in[j].src]);
        }
        if(c.no){
            // Reconstruct terminal() on a private Cell with its own RNG.
            z.out.src=c.out.src;
            U u=mix(z.oscillator ^ 0x9e3779b9u);
            I out_quad[4]={};
            for(int k=0;k<4;k++){int q=int(roll(u)%U(k+1));out_quad[k]=out_quad[q];out_quad[q]=I(k);}
            U texture=mix(u);
            int main=10+int(texture%5),side=1+int(texture%4);
            if(texture&16)side=-side;
            for(int k=0;k<4;k++)for(int j=0;j<4;j++){
                int d=(4+int(out_quad[k])-int(z.quad[j]))&3;
                z.out.weight[4*k+j]=I((d&1?side:main)*(d>1?-1:1));
            }
        }
        c=z;
        if(!c.na)REQUIRE(eq(c.aff,Edge{}));
        if(!c.no)REQUIRE(eq(c.out,Edge{}));
        for(int j=c.degree;j<FAN;j++)REQUIRE(eq(c.in[j],Edge{}));
    }
    ledger_topology(p);
}
inline void wipe47(Agent& a,const Agent& prior,int kind){
    if(kind==Bio){
        auto& p=a.p;
        reset_synapses(p);
        Frame47 x{},y{};pool_header(x,prior.p);pool_header(y,p);
        for(auto& lane:x.copy)lane=0;
        REQUIRE(eq(x,y));REQUIRE(!compare_agents(a,prior,kind).topology);
        EXACT("wipe.upkeep",upkeep(p),upkeep(prior.p));
    }else if(kind>=Trained){
        auto& x=a.tissue;
        for(int i=0;i<x.n;i++)x.z[i].x={};
        REQUIRE(x.same(prior.tissue,true));REQUIRE(x.frac==prior.tissue.frac);
        for(int i=0;i<x.n;i++)REQUIRE(eq(x.z[i].x,local::Vec{}));
    }else{
        if(kind==PubBand||kind==ExitBand){
            for(auto& v:a.mem.value)v=0;
            a.mem.transient.entry={};
        }else if(kind==CopyDemo)a.mem.axis={};
        else REQUIRE(eq(a.mem,prior.mem));
    }
}
inline int first_price47(const State& a,int kind){
    if(kind==Bio){ledger_topology(a.ag.p);return upkeep(a.ag.p);}
    if(kind>=Trained){auto& t=a.ag.tissue;return t.frac+t.n+9*t.outer+4*t.inner;}
    return 0;
}
inline void first_bill47(const State& st,int kind,int cost){
    const auto& m=st.meter;
    EXACT("wipe.maint",m.maint,cost/2048);
    int rem=kind==Bio?st.ag.p.frac:kind>=Trained?st.ag.tissue.frac:0;
    EXACT("wipe.fraction",rem,cost%2048);
    if(kind==Bio)ledger_topology(st.ag.p);
    else if(kind>=Trained){
        auto& t=st.ag.tissue;
        EXACT("wipe.topology.cells",t.n,m.cells+m.split/SPLIT);
        EXACT("wipe.topology.interior",t.inner,m.interior+m.axon/AXON);
        EXACT("wipe.topology.exterior",t.outer,m.exterior+m.terminal/TERMINAL);
    }
}

// Canonical, per-job contiguous arrays. Identical payloads share offsets
// only after full byte comparison within the same code and world.
struct Tape47 {
    Frame47 f[48]{};
    std::vector<Node47> nodes;
    std::vector<Link47> links;
    std::vector<Tile47> tiles;
    template<class T> static bool identical(const std::vector<T>& v,L a,L b,L n){
        return n==0||!std::memcmp(v.data()+a,v.data()+b,size_t(n)*sizeof(T));
    }
    void take(int row,int at,const Agent& a,int kind,bool alive,int id){
        Frame47& h=f[4*row+at];h.run_id=id;h.at=at;h.alive=alive;
        if(!alive)return;
        if(kind==Bio){
            const Pool& p=a.p;pool_header(h,p);h.offset=nodes.size();h.link_start=links.size();
            for(int i=0;i<p.n;i++){
                auto& c=p.z[i];nodes.push_back(node47(c));
                if(c.na)links.push_back(link47(c.aff));
                if(c.no)links.push_back(link47(c.out));
                for(int j=0;j<c.degree;j++)links.push_back(link47(c.in[j]));
            }
            h.link_count=L(links.size())-h.link_start;
        }else if(kind>=Trained){
            const auto& x=a.tissue;h.rng=x.rng;h.frac=x.frac;h.n=x.n;h.offset=tiles.size();
            h.counts[0]=x.outer;h.counts[1]=x.inner;
            for(int i=0;i<x.n;i++)tiles.push_back(tile47(x.z[i]));
        }else{
            const auto& v=a.mem;
            for(int j=0;j<3;j++)h.bands[j]=v.value[j];
            h.entry[0]=v.transient.entry.x;h.entry[1]=v.transient.entry.y;h.flee=v.transient.flee;
            h.axis[0]=v.axis.x;h.axis[1]=v.axis.y;
            return;
        }
        for(auto& g:f){
            if(&g==&h||!g.alive||h.n!=g.n||h.link_count!=g.link_count)continue;
            if(kind==Bio){
                if(!identical(nodes,h.offset,g.offset,h.n)||!identical(links,h.link_start,g.link_start,h.link_count))continue;
                nodes.resize(h.offset);links.resize(h.link_start);h.link_start=g.link_start;
            }else{
                if(!identical(tiles,h.offset,g.offset,h.n))continue;
                tiles.resize(h.offset);
            }
            h.offset=g.offset;break;
        }
    }
};
struct DemoSave47 {Agent after[4]; Run r[4];Trace tr[4];Sensory obs[4];};
} // namespace demo42
