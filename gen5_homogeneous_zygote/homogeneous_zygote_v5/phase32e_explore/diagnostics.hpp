#pragma once
#include "health.hpp"
// Read only, before any membrane update or mutation.
// 拍初冻结快照同状态公式比较. Neither a split event nor a second trajectory.
struct Diagnostics {
    tide::L maint_rent,bonded_total,created_total,max_H_load,burden_pos_ticks,all_cell_ticks;
    tide::L cmp_all_reduced,cmp_all_zeroed,cmp_gated_denom,cmp_gated_reduced,cmp_gated_zeroed,cap_hit_ticks;
    inline void before(const tide::Pool& p,const tide::DNA& gene,int stock,int cap){
        using namespace tide;
        const int8_t* g=gene.x;
        const int cost0=upkeep(p),bill0=cost0/2048,H_load=cost0-p.frac;
        const int g13_eff=ENABLE_G13 ? pos(int(g[13])) : 0;
        const int burden=int((L(H_load)*L(g13_eff))/2048);
        assert(stock>0 && H_load>=0 && H_load<=66596 && g13_eff<=127);
        assert(p.n>16 || (H_load<=1012 && (g13_eff>2 || !burden)));
        maint_rent+=bill0;
        if(H_load>max_H_load)max_H_load=H_load;
        burden_pos_ticks+=burden>0;
        all_cell_ticks+=p.n;
        const int energy=pos(stock-bill0),energy_density=pos(energy-BIRTH)/(1+H_load/4);
        const int basal=lo(1024,lo(2850,pos(energy-BIRTH+2850))*64/(64+H_load));
        const bool can_try_pool=(p.n<cap)&&(stock>bill0+SPLIT+2*AXON+8*TERMINAL);
        for(int i=0;i<p.n;i++){
            const Cell& c=p.z[i];
            const int enzyme=lo(96,40+g[48]/6+g[51]*c.dend/4096);
            const int supply=pos(BASE+c.flow_ema/32),coverage=lo(1024,supply*38);
            const int funding=coverage*210/(100+H_load);
            const int fuel=lo(1024,basal+funding+lo(1620,energy_density)*(148+g[52])/128);
            const int base_drive=enzyme+(int(g[49])/8)+((int(g[50])*int(c.activity))/4096);
            const int bound_drive=42+lo(50,energy_density);
            const int div_no_burden=lo(bound_drive,pos(base_drive))*fuel/256;
            const int div_with_burden=lo(bound_drive,pos(base_drive-burden))*fuel/256;
            const bool less=div_with_burden<div_no_burden;
            const bool zero=div_no_burden>0 && div_with_burden==0;
            assert(div_with_burden<=div_no_burden && (burden>0 || !less));
            cmp_all_reduced+=less;cmp_all_zeroed+=zero;
            if(c.refractory==0 && can_try_pool && div_no_burden>0){
                ++cmp_gated_denom;cmp_gated_reduced+=less;cmp_gated_zeroed+=zero;
            }
        }
    }
    inline void after(const tide::Pool& p,int cap){cap_hit_ticks+=p.n==cap;}
    inline void done(const tide::Pool& p,tide::L rent,tide::L cell_ticks){
        static_assert(tide::SPLIT==10 && tide::AXON==1 && tide::TERMINAL==2);
        bonded_total=p.bonded;created_total=p.created;
        assert(rent==maint_rent+10LL*p.divisions-5LL*p.deaths+bonded_total+2*created_total);
        assert(p.deaths==p.recycled && cell_ticks==all_cell_ticks);
    }
};
static_assert(sizeof(Diagnostics)==12*sizeof(tide::L));
