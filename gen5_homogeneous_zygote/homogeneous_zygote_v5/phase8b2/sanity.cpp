// Controllers in this translation unit are physical positive/negative controls only.
// Their actions have no access to Scene, absolute pose, material IDs or goal coordinates.
#include "world2d.hpp"
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
using namespace tide;
enum {Idle,Blind,Hill,Reflex,Learning,Forgetful,Walk,Orbit,Faint,Spiral,Agents};
struct Probe {
    int kind, preference[3],last;
    V direction;
    U seed;
    void start(int q,U r){
        *this={};kind=q;seed=r;last=-1;
        int x=int(roll(seed)%2049)-1024,y=int(roll(seed)%2049)-1024;
        direction=scale({x,y},1024,hi(1,norm({x,y})));
    }
    V action(const Sense& f,int de){
        if(kind==Idle)return {};
        if(kind==Blind)return limit(direction,1024);
        if(kind==Faint)return scale(direction,400,1024);
        if(kind==Hill||kind==Walk||kind==Orbit||kind==Spiral){
            int torque=(kind==Orbit?35:kind==Spiral?15:int(roll(seed)%121)-60);
            if(kind==Hill && de< -145)torque=500;
            V d=direction+scale({-direction.y,direction.x},torque,256);
            direction=scale(d,1024,hi(norm(d),1));
            return scale(direction,kind==Hill?740:960,1024);
        }
        if(kind==Learning && last>=0){
            if(de>HARD/2)preference[last]=5;
            else if(de>UNIT/2)preference[last]=-1;
            else if(de<-UNIT)preference[last]=-4;
        }
        last=-1;
        V w{},v{},c{},e{};
        int best=0,first=0,near=0;
        for(int i=0;i<K;i++){
            V dir=unit(i);
            c=c+scale(dir,f.x[3][i],1024);
            w=w+scale(dir,f.x[5][i],256);
            v=v-scale(dir,f.x[6][i],8192);
        }
        for(int j=0;j<3;j++){
            V a{};int pk=0;
            for(int i=0;i<K;i++){
                a=a+scale(unit(i),f.x[j][i],256);pk=hi(pk,f.x[j][i]);
            }
            if(pk>near){near=pk;last=j;}
            int score=pk*(2+preference[j]);
            if(score>best){best=score;e=a;first=pk;}
        }
        if(near<210)last=-1;
        if(kind==Reflex){
            V want=scale(c,88,hi(norm(c),110))+scale(w,1,12);
            return limit(scale(want-v,16,1),1024);
        }
        int speed=first>310?32:(first>140?49:86);
        V want=scale(e,speed,hi(1,norm(e)))+scale(w,1,14);
        if(best<32)want=scale(c,69,hi(1,norm(c)));
        V steer=scale(want-v,20,1);
        if(near>360)steer=limit(steer,680);
        return limit(steer,1024);
    }
};
struct Row{int x[Agents][8];};
Row play(int seed,int test){
    int line[4]={Idle,Blind,Reflex,Learning};int n=4;
    if(test==1)line[1]=Hill;
    if(test==2){line[0]=Walk;line[1]=Orbit;line[2]=Forgetful;}
    if(test==3){line[0]=Faint;line[1]=Spiral;}
    if(test>=4){n=1;line[0]=test-4;}
    Scene s;create(s,{seed,2,0,0},n);
    Row row{}; Probe control[4];Patch film[4]={};
    for(int i=0;i<n;i++){
        int k=line[(i+seed)%n];control[i].start(k,mix(seed+U(i)*95087));
    }
    for(int t=0;t<T;t++){
        V u[4]{};int rent[4]={};
        for(int i=0;i<n;i++)if(s.a[i].e){
            Sense f;see(s,i,film[i],f);
            u[i]=control[i].action(f,s.a[i].flow);rent[i]=10;
        }
        advance(s,u,rent);
    }
    for(int i=0;i<n;i++){
        Animal a=s.a[i]; int *p=row.x[control[i].kind];
        p[0]=pos(a.e-BIRTH);p[1]=a.e>0;p[2]=a.soft;p[3]=a.hard;
        p[4]=a.acid;p[5]=a.hurt;p[6]=a.failed;p[7]=a.cracks;
    }
    return row;
}
int main(int argc,char** argv){
    int start=atoi(argv[1]),count=atoi(argv[2]),panels=atoi(argv[3]);
    Row* data=new Row[count*panels];
    #pragma omp parallel for num_threads(16) schedule(dynamic)
    for(int i=0;i<count*panels;i++)data[i]=play(start+i%count,i/count);
    fwrite(data,sizeof(Row),count*panels,stdout);delete[]data;
}
