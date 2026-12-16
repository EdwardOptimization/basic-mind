#pragma once
#include "world2d.hpp"
namespace tide {
// External, non-heritable reference controls. No calls from the organism.
enum Probes {Idle,Mono,Shallow,Learn,LightOnly,SingleCone,Push};
inline Motor muscles(V v){
    v=limit(v,416); Motor z{};
    z.lane[v.x>=0?0:2]=ab(v.x);z.lane[v.y>=0?1:3]=ab(v.y);
    return z;
}
struct Probe {
    int pref[6],prior,hold; U jitter;
    V d[6],vhat,away,trial;
    int aa,ab0,ba,bb,trust,escape;
    V drive(V x,V speed,bool full){
        V v=speed;
        vhat=scale(vhat,224,256)+scale(d[3],1,7);
        for(int k=5;k>0;k--)d[k]=d[k-1];
        int c=dot(vhat,v),f=vhat.x*v.y-vhat.y*v.x;
        int t=vhat.x*v.x-vhat.y*v.y,h=vhat.x*v.y+vhat.y*v.x;
        if(norm(v)>50&&norm(vhat)>32){
            aa-=aa/85;ab0-=ab0/85;ba-=ba/85;bb-=bb/85;
            aa+=c/256;ab0+=f/256;ba+=t/256;bb+=h/256;
            trust+=norm(vhat)*norm(v)/256;
        }
        int a=aa/8,b=ab0/8,z=ba/8,y=bb/8;
        if(trust<11800){
            if(!norm(trial))trial={330,0};
            trial={(trial.x*255-trial.y*26)/256,(trial.y*255+trial.x*26)/256};
            trial=scale(trial,380,hi(1,norm(trial)));
            d[0]=trial;
        }else{
            bool flip=sq(a)+sq(b)<sq(z)+sq(y);
            if(flip){a=z;b=y;}
            int den=hi(1,norm({a,b}));
            d[0]={(x.x*a+x.y*b)/den,(flip?-1:1)*(x.y*a-x.x*b)/den};
        }
        if(full)d[0]=scale(d[0],416,hi(1,norm(d[0])));
        return limit(d[0],416);
    }
    Motor act(const Sense& f,int de,int kind,int peak,int samples=16,int scan=-1){
        if(kind==Idle)return {};
        V flow{},wall{},chem{},dirs[6]{},total{};
        int amp[6]={};
        for(int k=0;k<4;k++){
            V q=cardinal(k);
            for(int t=6;t<10;t++){
                int x=channel(f,t*K+16*k,nullptr);
                if(t==8)flow=flow-scale(q,x,450);
                if(t==7)wall=wall+scale(q,x,256);
                if(t==6)chem=chem+scale(q,x,256);
            }
            int a[6]={},sum=0;
            if(kind==SingleCone)a[0]=channel(f,peak*K+16*k,nullptr)*2;
            else for(int j=0;j<6;j++){
                int z=channel(f,j*K+16*k,nullptr);
                if(samples>1)z=(z+channel(f,j*K+16*k+8,nullptr))/2;
                a[j]=z;sum+=z;
            }
            for(int j=0;j<6;j++){
                int x=kind==Learn||kind==Push?pos((17*a[j]-sum*2)/5):a[j];
                dirs[j]=dirs[j]+scale(q,x,256);
                amp[j]+=x;
            }
        }
        if(kind==Learn||kind==Push){
            if(prior>0&&de<-310){
                pref[prior-1]=-1;
                escape=12;away=dirs[prior-1];
            }
            if(prior>0&&de>120)pref[prior-1]=2;
        }
        prior=0;
        int best=-1,jmax=0; V repel{};
        for(int j=0;j<6;j++){
            int m=norm(dirs[j]);
            if(pref[j]<0){repel=repel+dirs[j];continue;}
            int weight=m*(1+pref[j]*3);
            if(weight>best){best=weight;jmax=j;}
            total=total+dirs[j];
        }
        V target=(kind==Learn||kind==Push)?dirs[jmax]:total;
        if(kind==Shallow)target=chem;
        if(kind==Mono)target=target+scale(chem,2,1);
        int r=hi(1,norm(target));
        if(r>145)prior=jmax+1;
        V go=scale(target,320,r);
        if(r<80)go=go+scale(flow,2,1);
        go=go+scale(wall,1,3);
        if(norm(repel)>340&&r<360)go=go-scale(repel,1,2);
        V force=limit(scale(go,2,1)-flow,400);
        if(r>400){
            int mag=scan>=0?(r>scan*78+200?289:169):((pref[jmax]>0||kind!=Learn)?309:308);
            force=scale(target,mag,r);hold++;
        }
        if(escape){--escape;force=scale(away,-398,hi(1,norm(away)));}
        return muscles(drive(force,flow,kind==Push));
    }
};
}
