    z[early]=early_e-BIRTH;z[late]=a.e-early_e;
    z[late_rent]=a.rent-z[early_rent];
    z[R]=pos(a.e-BIRTH);z[final_e]=a.e;z[alive]=a.e>0;z[ticks]=a.aliveTicks;
    z[latency]=(a.e&&z[stable])?z[stable]:T+32;
    z[until_zero]=a.e?T+1:a.aliveTicks;
    z[terminal_n]=p.n;z[divs]=p.divisions;z[deaths]=p.deaths;z[term_degree]=p.bonded-p.pruned;
    z[motor]=a.motor;z[rent]=a.rent;z[hurt]=a.hurt;z[hits]=a.hits;
    z[income]=a.income;z[loss]=a.loss;z[absorbed]=a.absorbed;
    wiring_health(p,z[end_mount],z[end_reach]);
    connected(p,z,intervention);
    auto end=inventory(s);z[vol_resid]=end.v-start.v;
    for(int k=0;k<S;k++){z[chemical1+k]=end.m[k]-start.m[k];z[draw1+k]=s.extracted[k];}
    z[startV]=s.water0;z[endV]=end.v+s.boundaryV;z[netV]=s.boundaryV;
    for(int k=0;k<S;k++){
        z[pool0+k]=s.pool0[k];z[stock0+k]=s.stock0[k];
        z[ventOut+k]=s.ventOut[k];z[drainOut+k]=s.drainOut[k];z[signs+k]=s.eps[k];
        for(int j=0;j<s.nodes;j++){
            const Basin& b=s.b[j];z[poolEnd+k]+=b.m[k];
            if(b.kind==1&&b.band==k)z[storeEnd+k]+=b.store;
        }
    }
    assert(a.absorbed==a.income+a.loss);
    assert(!a.e||a.e==BIRTH+a.income-a.loss-a.aliveTicks*BASE-a.rent-a.motor-a.hurt);
