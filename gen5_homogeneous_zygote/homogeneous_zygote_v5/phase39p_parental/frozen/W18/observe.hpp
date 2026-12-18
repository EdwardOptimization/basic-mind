#pragma once
inline void observed_uptake(Lagoon& s,Observation& o){
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i];if(!a.e)continue;
        int j=boxof(s,a.p),count=0;
        if(a.contacts)continue;
        for(int l=i;l<s.n;l++)count+=s.a[l].e&&boxof(s,s.a[l].p)==j;
        Basin& b=s.b[j];int total=0,gain=0,cost=0,mass=0;
        for(int k=0;k<s.species;k++)total+=b.c[k];
        for(int k=0;k<s.species;k++){
            int take=lo(b.m[k]/count,s.umax*b.c[k]/(s.km+total));
            for(int who=i;who<s.n;who++)if(s.a[who].e && boxof(s,s.a[who].p)==j){
                assert(who<2 && !o.take[who][k]);o.take[who][k]=take;
            }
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
inline void observed_advance(Lagoon& s,const V* u,const int* rent,Observation& o){
    tide_step(s);int before[4];
    for(int i=0;i<s.n;i++){
        Animal& a=s.a[i];before[i]=a.e;if(!a.e)continue;
        a.aliveTicks++;int j=boxof(s,a.p);
        V w=velocity(s.b[j]),drift=w+scale(a.v-w,256-a.drag,256);
        V v=limit(drift+scale(u[i],1,a.mass),114);
        int mx=pos(norm2(v-w)-norm2(drift-w))*a.mass/15500+norm2(v-drift)/110;
        a.rent+=rent[i];a.motor+=mx;spend(a,BASE+mx+rent[i]);
        if(!a.e)continue;
        a.force={};a.v=v;a.p=a.p+v;confine(s,a,j);
    }
    for(int i=0;i<s.n;i++)for(int l=0;l<i;l++){
        Animal &a=s.a[i],&b=s.a[l];if(!a.e||!b.e)continue;
        assert(i==1 && l==0 && s.n==2);
        o.contact[0]=I(b.p.x);o.contact[1]=I(b.p.y);o.contact[2]=I(a.p.x);o.contact[3]=I(a.p.y);
        assert(o.contact[0]==b.p.x && o.contact[1]==b.p.y && o.contact[2]==a.p.x && o.contact[3]==a.p.y);
        V d=a.p-b.p;int rr=norm2(d);if(rr>=sq(2*RAD))continue;
        int ia=boxof(s,a.p),ib=boxof(s,b.p),r=hi(1,root(rr));V n=rr?scale(d,1024,r):V{};
        int z=pos(-dot(a.v-b.v,n)/1024)*5*a.mass*b.mass/(4*(a.mass+b.mass));
        V kick=scale(n,RAD-r/2+1,1024);
        a.p=a.p+kick;b.p=b.p-kick;
        a.v=a.v+scale(n,z/a.mass,1024);b.v=b.v-scale(n,z/b.mass,1024);
        a.force=a.force+scale(n,z/a.mass,1024);b.force=b.force-scale(n,z/b.mass,1024);
        impact(a,z/a.mass);impact(b,z/b.mass);confine(s,a,ia);confine(s,b,ib);
    }
    for(int i=0;i<s.n;i++)s.a[i].contacts=0;
    observed_uptake(s,o);
    ledger13(s,false);
    for(int i=0;i<s.n;i++)s.a[i].flow=s.a[i].e-before[i];
}
