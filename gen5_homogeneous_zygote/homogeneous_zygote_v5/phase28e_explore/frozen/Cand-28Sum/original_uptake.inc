HD void w18_uptake(Lagoon& s){
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i];if(!a.e)continue;
        int j=boxof(s,a.p),count=0;
        if(a.contacts)continue;
        for(int l=i;l<s.n;l++)count+=s.a[l].e&&boxof(s,s.a[l].p)==j;
        Basin& b=s.b[j];int total=0,gain=0,cost=0,mass=0;
        for(int k=0;k<s.species;k++)total+=b.c[k];
        for(int k=0;k<s.species;k++){
            int take=lo(b.m[k]/count,s.umax*b.c[k]/(s.km+total));
            b.m[k]-=take*count;s.extracted[k]+=take*count;mass+=take;
            gain+=take*pos(s.eps[k]);cost+=take*pos(-s.eps[k]);
            b.c[k]=density(b.m[k],b.water);
        }
        for(int l=i;l<s.n;l++)if(s.a[l].e&&boxof(s,s.a[l].p)==j){
            Animal& z=s.a[l];z.e=pos(z.e+gain-cost);z.income+=gain;z.loss+=cost;z.absorbed+=mass;
        }
        for(int l=i+1;l<s.n;l++)if(boxof(s,s.a[l].p)==j)s.a[l].contacts=1;
    }
}
