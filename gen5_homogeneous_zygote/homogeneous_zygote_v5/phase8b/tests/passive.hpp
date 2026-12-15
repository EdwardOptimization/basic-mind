// Post-primary reader injected only in a disposable copy of the trial executive.
// All observed arguments are const. Each worker owns one slot at a time.
namespace reader {
struct Case {
    int observed=0,opportunities=0,positive=0,highest=-4096,lowest_mean=2048;
    int peak_mean=-2048, msg_events=0, lanes=0, floor_gate=0;
    int after_n=0,after_total=0,after_clip=0,prior_n=0,prior_total=0,prior_clip=0;
    int weights=0, nonzero=0, traces=0, send_scale=0;
    void observe(const Organism &o,const DNA &g,const Work &w,bool prior_hit) {
        assert(o.n==1 && o.cells[0].key && g[20]==-4 && g[21]==-4 && g[22]==-2 && g[23]==-7);
        ++observed;
        const auto &q=o.cells[0]; // The genome never actually divided, asserted above at every act.
        if(o.clock>0){
            ++opportunities;
            int p=12*g[20]+g[21]*q.activity/32+g[22]*o.feeling/16+g[23]*q.mean/32;
            positive+=int(p>0);highest=std::max(p,highest);
            lowest_mean=std::min(q.mean,lowest_mean);
            peak_mean=std::max(q.mean,peak_mean);
            assert(q.activity>=absq(q.mean));
            if(q.mean>=-173)assert(p<=0);
        }
        for(int k=0;k<K;++k){
            ++lanes;msg_events+=int(w.msg[0][k]!=0);floor_gate+=int(w.rate[0][k]==1);
        }
        for(int k=0;k<o.na;++k){
            const int x=absq(o.command[k]);assert(x<=1024);
            if(prior_hit) {++after_n;after_total+=x;after_clip+=int(x==1024);}
            else {++prior_n;prior_total+=x;prior_clip+=int(x==1024);}
        }
    }
    void snapshot(const Organism &o) {
        weights=nonzero=traces=send_scale=0;
        auto count=[&](const Bundle &edge){
            if(edge.on)for(int k=0;k<K;++k){
                ++weights;
                nonzero+=int(edge.w[k]!=0);traces+=int(edge.e[k]!=0);
                send_scale+=int(edge.w[k]/256!=0);
            }
        };
        for(int i=0;i<o.ns;++i)count(o.input[0][i]);
        for(int j=0;j<o.na;++j)count(o.output[0][j]);
        assert(weights==o.edges*K);
    }
};
static Case slots[4*PANEL];
static void write() {
    std::ofstream out("telemetry.csv");
    out<<"domain,uid,observed,opportunities,pressure_positive,pressure_max,mean_min,mean_max,"
        "input_nonzero,lanes,floor_gate,prior_n,prior_total,prior_clip,after_n,after_total,after_clip,"
        "weights,nonzero,traces,send_scale\n";
    for(int dom=0;dom<4;++dom)for(int j=0;j<PANEL;++j){
        auto &v=slots[dom*PANEL+j];
        out<<dom<<','<<81000000+1000000*dom+j<<','<<v.observed<<','<<v.opportunities<<','<<v.positive
           <<','<<v.highest<<','<<v.lowest_mean<<','<<v.peak_mean<<','<<v.msg_events<<','<<v.lanes
           <<','<<v.floor_gate<<','<<v.prior_n<<','<<v.prior_total<<','<<v.prior_clip<<','<<v.after_n
           <<','<<v.after_total<<','<<v.after_clip<<','<<v.weights<<','<<v.nonzero<<','<<v.traces
           <<','<<v.send_scale<<'\n';
    }
    out.close();assert(out.good());
}
}
