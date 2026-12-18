
        if(a.e){
            int site=boxof(s,a.p);if(site!=last_pool){z[visits]++;z[late_visits]+=t>=T/2;last_pool=site;}
            z[open_motion]+=norm(a.v);
            if(!z[first_r]&&a.e>BIRTH)z[first_r]=t+1;
            if(!z[first_g]&&a.income)z[first_g]=t+1;
            z[interact]+=a.flow+BASE>0;
        }
        mark(z[bodyhash],U(a.p.x+32768*a.p.y)^U(a.e)*73481u);
        mark(z[waterhash],U(s.boundaryV)^U(s.boundaryM[t%6])*6437u);
        if((t+1)%32==0){
            streak=a.e>initial?streak+1:0;initial=a.e;
            if(!z[stable]&&streak>=3)z[stable]=t+1;
            z[blockE+t/32]=a.e;
        }
        if((t+1)%96==0){
            int w=t/96;
            z[epE+w]=a.e;
            const Lagoon& observed_state=s;
            int mask=0;
            for(int j=0;j<s.nodes;j++){
                const Basin& b=observed_state.b[j];
                if(b.kind==1){
                    assert(!(mask&(1<<b.band)));
                    mask|=1<<b.band;
                    z[store96+S*w+b.band]=b.store;
                }
            }
            assert(mask==63);
            z[positive96+w]=a.income-previous_income;
            previous_income=a.income;
        }
        if(t+1==T/2){early_e=a.e;z[early_rent]=a.rent;}
