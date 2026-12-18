#pragma once
// Read-only, no simulation calls. All graph storage is private to the CPU worker.
struct GraphScratch {
    int head[CAP],to[CAP*FAN],next[CAP*FAN],work[CAP],last_dst[CAP];
    bool other[CAP],self[CAP],back[CAP];

    // The only vertices queried are pure internal. They cannot be any seed,
    // so every counted path from/to a seed necessarily has at least one edge.
    void reach(const Pool& p,int m,bool *seen,bool reversed,bool other_start){
        int first=0,last=0;
        std::memset(seen,0,p.n*sizeof(bool));
        auto push=[&](int u){
            if(!seen[u]){assert(last<p.n);seen[u]=true;work[last++]=u;}
        };
        if(other_start){
            for(int i=0;i<p.n;++i)if(i!=m && p.z[i].na>0)push(i);
        }else if(reversed || p.z[m].na>0) push(m);
        while(first<last){
            const int u=work[first++];
            if(reversed){
                const Cell& c=p.z[u];
                for(int l=0;l<c.degree;++l)push(c.in[l].src);
            }else for(int l=head[u];l>=0;l=next[l])push(to[l]);
        }
    }
};
static bool pure(const Cell& c){return !c.na && !c.no;}
static void snapshot_wiring(const Pool& p,int cap,WiringSnapshot& out,GraphScratch& g){
    assert(p.n>=1 && p.n<=cap && cap<=CAP);
    int m=-1;
    out.n_cells=p.n;
    for(int i=0;i<p.n;++i){
        g.head[i]=g.last_dst[i]=-1;
        const Cell& c=p.z[i];
        assert(c.na>=0 && c.no>=0 && c.degree>=0 && c.degree<=FAN && c.degree<p.n);
        out.n_sensory+=c.na>0;
        out.n_pure_internal+=pure(c);
        out.n_full_fan_all+=c.degree==FAN;
        out.n_full_fan_internal+=pure(c) && c.degree==FAN;
        if(c.no>0){++out.n_motor;m=i;}
    }
    assert(out.n_motor==p.muscular && (p.muscular==0||p.muscular==1));
    assert(cap!=16 || !out.n_full_fan_all);
    if(m>=0){
        out.motor_coattached=p.z[m].na>0;
        out.motor_deg=p.z[m].degree;
        out.motor_full_fan=out.motor_deg==FAN;
    }
    assert(out.n_sensory+out.n_pure_internal+out.n_motor-out.motor_coattached==p.n);
    int n=0;
    for(int dst=0;dst<p.n;dst++){
        const Cell& c=p.z[dst];
        for(int l=0;l<c.degree;l++){
            const Edge& e=c.in[l];
            int u=e.src;
            assert(u>=0 && u<p.n && u!=dst && g.last_dst[u]!=dst);
            g.last_dst[u]=dst; // unique directed edges imply unique two-hop intermediates
            g.to[n]=dst;g.next[n]=g.head[u];g.head[u]=n++;
            if(dst!=m)continue;
            int cond=0;
            for(I v:e.weight)cond+=ab(int(v));
            cond/=4;
            out.motor_cond_total+=cond;
            const Cell& src=p.z[u];
            if(!pure(src))continue;
            ++out.motor_in_internal;
            out.motor_cond_internal+=cond;
            bool other=false,self=false;
            for(int k=0;k<src.degree;++k){
                int s=src.in[k].src;
                assert(0<=s && s<p.n);
                if(p.z[s].na>0){
                    if(s==m)self=true;
                    else other=true;
                }
            }
            out.relay_2hop_other+=other;
            out.relay_2hop_self_only+=self && !other;
        }
    }
    assert(n==p.bonded-p.pruned);
    out.n_edges_total=n;
    out.status=m<0?1:(out.motor_cond_total==0?2:3);
    if(m<0)return;
    g.reach(p,m,g.other,false,true);
    g.reach(p,m,g.self,false,false);
    g.reach(p,m,g.back,true,false);
    for(int u=0;u<p.n;++u)if(pure(p.z[u]) && g.back[u]){
        out.relay_anypath_other+=g.other[u];
        out.relay_anypath_self_only+=!g.other[u] && g.self[u];
    }
    assert(out.relay_2hop_other<=out.relay_anypath_other);
    assert(out.relay_2hop_other+out.relay_2hop_self_only<=out.relay_anypath_other+out.relay_anypath_self_only);
    assert(out.motor_cond_internal<=out.motor_cond_total && out.motor_in_internal<=out.motor_deg);
}

// Synthetic topology identities only. Neither a world nor a genome is loaded.
static void wiring_checks(){
    auto pool=std::make_unique<Pool>();
    auto g=std::make_unique<GraphScratch>();
    auto& p=*pool;
    auto observe=[&](){WiringSnapshot out{};snapshot_wiring(p,16,out,*g);return out;};
    p.n=6;
    p.z[0].na=p.z[1].na=4;
    assert(observe().status==1);
    p.z[0].no=4;p.muscular=1;
    assert(observe().status==2);
    auto add=[&](int src,int dst,int v){
        auto& c=p.z[dst];
        Edge& e=c.in[c.degree++];
        e.src=src;e.weight[0]=I(v);p.bonded++;
    };
    add(0,2,4);add(2,0,-3);
    auto a=observe();
    assert(a.status==2 && a.motor_cond_total==0 && a.relay_2hop_self_only==1 && a.relay_anypath_self_only==1);
    add(1,0,-7);
    a=observe();
    // 1->0->2->0 passes through the motor before returning. Edge remainders do not pool.
    assert(a.status==3 && a.motor_cond_total==1 && !a.motor_cond_internal && a.motor_in_internal==1);
    assert(a.relay_anypath_other==1 && !a.relay_anypath_self_only && a.relay_2hop_self_only==1);
    add(1,3,1);add(0,3,7);add(3,0,9);add(1,4,9);add(5,0,1);
    a=observe();
    assert(a.motor_cond_total==3 && a.motor_cond_internal==2 && a.motor_in_internal==3);
    assert(a.relay_2hop_other==1 && a.relay_2hop_self_only==1 && a.relay_anypath_other==2);
    p.z[0].na=0;
    a=observe();
    assert(!a.motor_coattached && !a.relay_2hop_self_only && a.relay_anypath_other==2);
}
