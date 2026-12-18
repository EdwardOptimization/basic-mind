#include "audit.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <memory>
#include <initializer_list>
using namespace tide;
V rot(V a,int g){
    if(g&4)a.x=-a.x;
    for(int k=0;k<(g&3);k++)a={-a.y,a.x};
    return a;
}
int dir(int i,int g){return ((g&4?2-i:i)+(g&3))&3;}
bool same(V a,V b){return a.x==b.x&&a.y==b.y;}
Lagoon transform(const Lagoon& s,int g){
    Lagoon t=s;
    for(int j=0;j<NV;j++){
        int k=transform_index(j,g);auto& b=t.b[k];
        b=s.b[j];b.flux=rot(b.flux,g);b.rx=b.ry=b.ox=b.oy=0;
        for(int l=0;l<4;l++){
            if(dir(l,g)==0)b.rx=pore(s,j,l);
            if(dir(l,g)==1)b.ry=pore(s,j,l);
        }
    }
    V origin=centre(s,24);
    for(int i=0;i<s.n;i++){
        auto& a=t.a[i];a.p=origin+rot(a.p-origin,g);a.force=rot(a.force,g);a.v=rot(a.v,g);
        int chart=a.eye,angle=(g&3)*16384+((g&4)?32768-chart:chart);
        a.eye=a.limb=(angle&65535)|((chart&65536)^((g&4)<<14));
    }
    return t;
}
void equivariance(){
    U r=1379999971u;
    for(int g=0;g<8;g++){
        Lagoon s{};flood(s,{1379999972,4,1379999973,16,1},4);
        auto t=transform(s,g);Budget x=inventory(s);
        for(int h=0;h<T;h++){
            V a[4],b[4];int fees[4]={};
            for(int i=0;i<4;i++){
                a[i]=limit(V{int(roll(r)%769)-384,int(roll(r)%769)-384},416);b[i]=rot(a[i],g);
                assert(same(rot(rotate(a[i],s.a[i].limb),g),rotate(a[i],t.a[i].limb)));
            }
            advance(s,a,fees);advance(t,b,fees);balance(t,x);balance(s,x);
            for(int j=0;j<NV;j++){
                auto& u=s.b[j];auto& w=t.b[transform_index(j,g)];
                assert(w.store==u.store);assert(w.water==u.water&&same(rot(u.flux,g),w.flux));
                for(int l=0;l<S;l++)assert(u.m[l]==w.m[l]&&u.c[l]==w.c[l]);
            }
            for(int i=0;i<4;i++){
                auto& u=s.a[i];auto& v=t.a[i];V o=centre(s,24);
                assert(u.e==v.e&&same(rot(u.p-o,g),v.p-o)&&same(rot(u.v,g),v.v)&&same(rot(u.force,g),v.force));
                Sense f,h2;Patch l;see(s,i,l,f);see(t,i,l,h2);
                for(int k=0;k<D;k++)for(int d=0;d<8;d++)
                    assert(f.x[k][d]==h2.x[k][((g&4?4-d:d)+2*g)&7]);
                Transit ta{},tb{};Animal p=u,q=v;p.ds=q.ds=0;
                afferent(ta,f,p,0);afferent(tb,h2,q,0);
                assert(!memcmp(&f,&h2,sizeof f));
            }
        }
    }

}
int main(){
    equivariance();
    int dry=0;
    for(int i=0;i<1024;i++)dry+=pos(period(i+44,12000)-3600)==0;
    assert(dry==595);
    printf("{\"D4\":8,\"seed\":1379999972,\"ticks_per_transform\":768,\"frames\":24576,\"zero_c_phases\":%d,\"water\":0,\"solutes\":[0,0,0,0,0,0]}\n",dry);
}
