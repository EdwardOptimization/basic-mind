#include "witness.h"
namespace check2 {
class Terrain{
    int room=0;
public:
    Scene data;
    explicit Terrain(Scene scene):data(scene){room=random(data.seed,0,301)%data.total;}
    bool rotated(int i)const{
        if(data.mode<2)return false;
        if(data.fixed)return data.fixed==2;
        return (i+int(data.offset))%160>=80;
    }
    Sense observation(int t,int){
        if(data.mode<=3)room=random(data.seed,t,302)%data.total;
        I dead=damaged(data,rotated(t)&&data.mode==3);
        return read_surface(data,t,room%4,room/4,dead);
    }
    Outcome step(int t,int motor,int){
        int poison=random(data.seed,room,303)%5+1;
        int ordinal=random(data.seed,room,304)%4;
        if(rotated(t))ordinal=(ordinal+int(random(data.seed,room,305)%3)+1)%4;
        int route=poison;
        for(int i=0;i<=ordinal;i++)route=route==5?1:route+1;
        int value=0;
        if(motor){
            if(data.mode==0)value=motor==route?18:1;
            else if(motor==route)value=rotated(t)?14:24;
            else if(motor==poison)value=(data.mode==5&&random(data.seed,room,309)%4==0)?-96:-48;
            else if(data.mode<4)value=1;
        }
        if(data.mode==5&&value>0&&random(data.seed,t,308)%7==0)value=0;
        if(data.mode>=4){
            if(motor==0||random(data.seed,t,307)%8==0)room=int(random(data.seed,t,310)%data.total);
            else room=(room+motor*(1+random(data.seed,room,306)%data.total))%data.total;
        }
        return {value,true};
    }
};
extern "C" int pasture(const DNA* genes,const Scene* fields,int groups,int p,int n,int length,int cut,int branch,Book* dst,Frame* stream){
    #pragma omp parallel for schedule(dynamic,32)
    for(int row=0;row<groups*p*n;row++){
        Individual brain{};Terrain earth(fields[(row/(n*p))*n+row%n]);
        Book out{};
        follow(brain,earth,genes[row/n],length,cut,branch,out,stream?stream+size_t(row)*length:nullptr);
        dst[row]=out;
    }
    return 0;
}
}
