HD void uptake(Lagoon& s){
    // One relaxation per living seat, before forming any pool group.
    // Each species can add at most umax (1850) per tick: T*1850 fits int32.
    int active=0,site[4]={};
    for(int l=0;l<s.n;l++)if(s.a[l].e>0){
        active|=1<<l;
        site[l]=boxof(s,s.a[l].p);
        for(int k=0;k<S;k++)s.sat[l][k]=pos(s.sat[l][k]-48);
    }
    for(int i=0;i<s.n;i++){
        if(!(active&(1<<i)))continue;
        const int j=site[i];
        int members=0,count=0;
        for(int l=0;l<s.n;l++)if((active&(1<<l)) && site[l]==j){
            members|=1<<l;++count;
        }
        active&=~members;
        Basin& b=s.b[j];
        int total=0, gain[4]={},cost[4]={},mass[4]={},positive[4]={};
        for(int k=0;k<S;k++)total+=b.c[k];
        for(int k=0;k<S;k++){
            const int share=b.m[k]/count;
            int drawn=0;
            for(int l=0;l<s.n;l++)if(members&(1<<l)){
                const int take=lo(share,int(L(s.umax)*b.c[k]/(L(s.km)+total+s.sat[l][k])));
                s.sat[l][k]+=take;
                drawn+=take;mass[l]+=take;
                gain[l]+=take*pos(s.eps[k]);
                cost[l]+=take*pos(-s.eps[k]);
                positive[l]+=int(take>0 && s.eps[k]>0);
            }
            b.m[k]-=drawn;s.extracted[k]+=drawn;
            b.c[k]=density(b.m[k],b.water);
        }
        for(int l=0;l<s.n;l++)if(members&(1<<l)){
            Animal& z=s.a[l];
            z.e=pos(z.e+gain[l]-cost[l]);
            z.income+=gain[l];z.loss+=cost[l];z.absorbed+=mass[l];
            s.multi_pos_ticks[l]+=int(positive[l]>=2);
        }
    }
}
