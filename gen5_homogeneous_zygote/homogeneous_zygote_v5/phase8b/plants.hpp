#pragma once
// HELD-OUT ENVIRONMENTS. The controller has no pointers into these objects.
#include <mujoco/mujoco.h>
#include <openssl/sha.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <stdexcept>
#include <iomanip>
#include "kernel.hpp"
namespace assays {
using std::abs; using std::min; using std::max; using std::clamp;
using germ::mix; using germ::U;
constexpr int MS=24,MA=6,STEPS=64,ROUNDS=33,AWAKE=131072;
struct Proof {
    SHA256_CTX sha;
    Proof(){SHA256_Init(&sha);}
    template<class T> void put(const T *d,size_t n){SHA256_Update(&sha,d,n*sizeof(T));}
    template<class T> void push(const T &v){put(&v,1);}
    void finish(unsigned char *h){SHA256_Final(h,&sha);}
};
struct Dice {
    U key;
    U draw(){key=mix(key+0x758f38c3u);return key;}
    double fr(){return double(draw())/4294967296.;}
    double span(double a,double b){return a+(b-a)*fr();}
    int bit(){return draw()&1u?1:-1;}
};
inline int sample(double x){return int(std::lrint(1024*clamp(x,-1.,1.)));}
struct Pin { int from,sign; double offset,gain; };
struct Cable {
    Pin wire[MS];
    void setup(int n,Dice &rng,double bias){
        for(int i=0;i<n;++i){
            int k=int(rng.draw()%unsigned(i+1));
            if(k!=i)wire[i]=wire[k];
            wire[k]={i,rng.bit(),rng.span(-bias,bias),rng.span(.84,1.14)};
        }
    }
    double read(int j,double x) const {
        const Pin &p=wire[j]; return clamp(p.sign*p.gain*x+p.offset,-1.,1.);
    }
};
struct Incident {
    double peak=0,impulse=0,progress=0,flux=0,kinetic=0;
    int shattered=0, goal=0, touched=0, ticks=0;
};
struct Plant {
    int domain,ns,na,sub,delay_a,delay_s,side=1,mode=1,lap=0;
    U seed;
    double offset=0,limit=0,friction=0,heavy=0,stiff=0,stop=0,previous=0;
    double last_force=0,last_load=0,raw[MS]{},out[MA]{};
    int buffer[6][MS]{},queue[6][MA]{};
    Cable input[2]{},output[2]{};
    double stock[6]{},change[6]{},B[6][4]{},desired[6]{},rho[6]{};
    mjModel* m=nullptr; mjData* d=nullptr;
    int passes=0,hit=0,exposed=0;
    Plant(const Plant&)=delete;
    Plant& operator=(const Plant&)=delete;
    ~Plant(){if(d)mj_deleteData(d); if(m)mj_deleteModel(m);}
    Plant(int dom,U address):domain(dom),seed(address){
        Dice r{mix(address^0xa613822u)};
        ns=dom==0?16:(dom==1?14:19); na=dom==0?3:(dom==1?2:4);
        sub=dom==0?3+int(r.draw()%2):(dom==1?4:1);
        delay_s=dom==0?1:1+int(r.draw()%3); delay_a=dom==0?1:1+int(r.draw()%4);
        for(int k=0;k<2;++k){
            input[k].setup(ns,r,.081);
            output[k].setup(na,r,.045);
        }
        side=r.bit();
        if(dom<=1) {
            std::ostringstream xml; xml<<std::setprecision(15);
            xml<<R"(<mujoco model="unseen"><compiler angle="radian" autolimits="true"/>
                <option timestep=")"<<(dom==0?.005:.004)<<R"(" gravity="0 0 -9.81" integrator="implicitfast" iterations="30"/>
                <default><geom friction=".52 .003 .0001" solref=".011 1" solimp=".92 .97 .002" condim="3"/></default>
                <worldbody>)";
            if(dom==0) arm(xml,r); else tool(xml,r);
            xml<<"</actuator></mujoco>";
            char err[2048]={};
            mjSpec *desc=mj_parseXMLString(xml.str().c_str(),nullptr,err,sizeof(err));
            if(!desc) throw std::runtime_error(err);
            m=mj_compile(desc,nullptr);
            if(!m)throw std::runtime_error(mjs_getError(desc));
            mj_deleteSpec(desc); d=mj_makeData(m);
            if(m->nu!=na || m->nq!=(dom==0?4:5)) throw std::runtime_error("bad joint count");
        } else {
            limit=r.span(1.30,1.65); heavy=r.span(.08,.23);
            for(int i=0;i<6;++i) {
                rho[i]=r.span(.125,.27);
                for(int j=0;j<4;++j) B[i][j]=r.span(-.6,.6);
                desired[i]=0;
            }
            double scale=0;
            for(int i=0;i<6;++i){
                desired[i]=B[i][0]-.75*B[i][1]+.7*B[i][2]-.62*B[i][3];
                scale=max(scale,abs(desired[i]));
            }
            for(int i=0;i<6;++i) desired[i]=std::tanh(.94*desired[i]/max(scale,.05));
        }
    }
    void arm(std::ostringstream &x,Dice &r){
        // A vertical-axis revolute base, shoulder and elbow. A ball tip slides
        // between the two ears of a spring bolt. Only one direction clears it.
        heavy=r.span(.072,.16); stiffness_arm(x,r);
        offset=r.span(-.0016,.0016);
        limit=r.span(6.5,13.5);
        stop=.024;
        x<<R"(<body name="bolt" pos=".368 )"<<offset<<R"( .35">
            <joint name="slide" type="slide" axis="0 1 0" stiffness=")"<<stiff<<R"(" damping="1.6" frictionloss=")"<<friction
         <<R"(" range=")"<<(side>0?-.009:-.046)<<" "<<(side>0?.046:.009)<<R"(" solreflimit=".011 1"/>
            <geom type="box" pos="0 .032 0" size=".032 .007 .033" mass=")"<<heavy/2<<R"("/>
            <geom type="box" pos="0 -.032 0" size=".032 .007 .033" mass=")"<<heavy/2<<R"("/>
          </body></worldbody><actuator>
            <motor joint="base" gear=".93"/>
            <motor joint="shoulder" gear="1.1"/>
            <motor joint="elbow" gear=".63"/>)";
    }
    void stiffness_arm(std::ostringstream &x,Dice &r){
        stiff=r.span(11,31);friction=r.span(.018,.12);
        double first=r.span(.099,.15),second=r.span(.065,.12);
        x<<R"(<body pos="0 0 .35"><joint name="base" type="hinge" axis="0 0 1" range="-.59 .59" damping=".13" armature=".012"/>
           <geom type="sphere" size=".025" mass=".08" contype="0" conaffinity="0"/>
           <body>
             <joint name="shoulder" type="hinge" axis="0 1 0" damping=".47" stiffness="7" armature=".02" range="-.65 .65"/>
             <geom type="capsule" fromto="0 0 0 .194 0 .062" size=".015" contype="0" conaffinity="0" mass=")"<<first<<R"("/>
             <body pos=".194 0 .062">
               <joint name="elbow" type="hinge" axis="0 1 0" damping=".22" stiffness="3" armature=".008" range="-.85 .85"/>
               <geom type="capsule" fromto="0 0 0 .174 0 -.062" size=".012" contype="0" conaffinity="0" mass=")"<<second<<R"("/>
               <geom name="tip" type="sphere" pos=".174 0 -.062" size=".018" mass=".038"/>
             </body>
           </body>
        </body>)";
    }
    void tool(std::ostringstream &x,Dice &r){
        // Frictional planar guide rails. No actuator or spring on the payload.
        heavy=r.span(.079,.225); friction=r.span(.045,.22); limit=r.span(4.2,9.6);
        offset=r.span(.052,.067)*side;stop=r.span(.084,.108);stiff=r.span(.22,.52);
        x<<R"(<body name="carriage" pos="0 0 .06">
            <joint name="tx" type="slide" axis="1 0 0" damping="1.5" range="-.215 .215"/>
            <joint name="ty" type="slide" axis="0 1 0" damping="1.85" stiffness="13" range="-.086 .086"/>
            <geom name="tip" type="sphere" size=".021" mass=".183"/>
          </body>
          <body name="block" pos=")"<<offset<<" "<<r.span(-.007,.007)<<R"( .06">
            <joint type="slide" axis="1 0 0" damping=")"<<stiff<<R"(" frictionloss=")"<<friction<<R"("/>
            <joint type="slide" axis="0 1 0" damping=".59" frictionloss=")"<<friction<<R"("/>
            <joint type="hinge" axis="0 0 1" damping=".005" frictionloss=".0004"/>
            <geom type="box" size=".023 .035 .023" mass=")"<<heavy<<R"(" friction=")"<<r.span(.3,.85)<<R"( .001 .001"/>
          </body>
          <geom type="box" pos=")"<<offset+side*(stop+.032)<<R"( 0 .06" size=".009 .14 .055"/>
          </worldbody><actuator>
          <motor joint="tx" gear="2.2"/>
          <motor joint="ty" gear="1.46"/>)";
    }
    void reset(int round){
        lap=round;
        mode=side*(1-2*((round/6)%2)); passes=hit=exposed=0;
        previous=last_force=last_load=0;
        if(m){
            mj_resetData(m,d);
            mj_forward(m,d);
        } else {
            for(int i=0;i<6;++i)stock[i]=change[i]=0;
            previous=state_score();
        }
        std::memset(queue,0,sizeof(queue));
        std::memset(buffer,0,sizeof(buffer));
    }
    int wiring() const {return int(domain==2 && lap>=16);}
    void observe(int t,int *seen){
        if(domain==0) {
            for(int i=0;i<3;++i) {
                raw[i]=d->qpos[i]*4; raw[i+3]=d->qvel[i]*.35;
                raw[i+6]=d->qfrc_constraint[i]*.65;raw[i+9]=d->qfrc_actuator[i];
            }
            raw[12]=d->qpos[3]*25; raw[13]=d->qvel[3]*2;
            raw[14]=last_force/12; raw[15]=last_load/9;
        } else if(domain==1){
            for(int i=0;i<5;++i) {
                raw[i]=d->qpos[i]*(i==4?.65:6.5);raw[i+5]=d->qvel[i]*(i==4?.09:1.25);
            }
            raw[10]=(offset+d->qpos[2]-d->qpos[0])*9;
            raw[11]=(m->body_pos[7]+d->qpos[3]-d->qpos[1])*10;
            raw[12]=last_force/8;raw[13]=last_load/6;
        } else {
            for(int i=0;i<6;++i){
                raw[i]=stock[i];raw[i+6]=desired[i]-stock[i];raw[i+12]=change[i]*3.5;
            }
            raw[18]=(t<3 && lap%6==0)?mode*.9:0;
        }
        const auto &pins=input[wiring()];
        for(int j=0;j<ns;++j){
            buffer[t%6][j]=sample(pins.read(j,raw[pins.wire[j].from]));
            seen[j]=t<delay_s?0:buffer[(t+6-delay_s)%6][j];
        }
    }
    Incident advance(int t,const int *cmd,Proof &hash){
        const auto &pins=output[wiring()];
        for(int j=0;j<na;++j){
            queue[t%6][j]=cmd[pins.wire[j].from];
            out[j]=t<delay_a?0:pins.read(j,queue[(t+6-delay_a)%6][j]/1024.);
        }
        Incident ev;
        hash.put(out,na);
        if(m){
            for(int j=0;j<na;++j)d->ctrl[j]=out[j];
            for(int k=0;k<sub;++k){
                mj_step(m,d);
                last_force=last_load=0;
                hash.put(d->qpos,m->nq);hash.put(d->qvel,m->nv);
                hash.push(d->ncon);
                for(int i=0;i<d->ncon;++i){
                    mjtNum f[6]={}; mj_contactForce(m,d,i,f);
                    hash.put(f,6); last_force=max(last_force,abs(f[0]));
                    last_load+=abs(f[1])+abs(f[2]); ev.touched=1;
                    ev.impulse+=abs(f[0])*m->opt.timestep;
                }
                ++ev.ticks; ev.peak=max(ev.peak,last_force);
                double disp=domain==0?d->qpos[3]:d->qpos[2];
                ev.progress=clamp(disp*side/(domain==0?stop:stop*.75),-1.,1.);
                double lateral=domain==1?abs(d->qpos[3]):0.;
                hit|=int(ev.progress>=1. && lateral<.043);
                for(int j=0;j<m->nv;++j) ev.kinetic+=d->qvel[j]*d->qvel[j];
                if(last_force>limit){ev.shattered=1;break;}
            }
        } else network(t,ev,hash);
        ev.goal=domain==2?int(passes>=12):hit;
        double y=ev.progress;
        ev.flux=1152.*(y-previous)+112*std::pow(max(0.,y),2)+960*(ev.goal && !exposed);
        exposed|=ev.goal; previous=y;
        return ev;
    }
    double state_score() const {
        double err=0,norm=0;
        for(int j=0;j<6;++j){err+=std::pow(stock[j]-desired[j],2); norm+=desired[j]*desired[j];}
        return clamp(1.-std::sqrt(err/max(norm,.01)),-1.,1.);
    }
    void network(int t,Incident &ev,Proof &hash){
        double a[6];
        for(int j=0;j<6;++j){
            double z=.33*std::sin(.97*t+.9*j+lap*1.61);
            for(int k=0;k<4;++k) z+=1.8*B[j][k]*out[k]*mode;
            z+=.21*std::sin(stock[(j+1)%6]*2.4)-.18*stock[(j+5)%6]*stock[(j+3)%6];
            a[j]=stock[j]+rho[j]*(std::tanh(z)-stock[j])+heavy*change[j];
            ev.peak=max(ev.peak,abs(z)*.38+.65*abs(a[j])+abs(a[j]-stock[j]));
        }
        for(int j=0;j<6;++j){change[j]=a[j]-stock[j];stock[j]=a[j];}
        ev.progress=state_score();ev.ticks=1;
        passes+=int(t>=STEPS-16 && ev.progress>=.40);
        ev.shattered=int(ev.peak>limit);
        hash.put(stock,6);hash.push(ev.peak);
    }
};
} // namespace assays
