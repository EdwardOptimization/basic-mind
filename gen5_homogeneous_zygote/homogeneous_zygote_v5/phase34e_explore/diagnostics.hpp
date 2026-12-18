#pragma once
#include "health.hpp"
// Read-only counters. Maintenance is billed on the pre-tick tissue.
struct Diagnostics {
    tide::L maint_rent,bonded_total,created_total,max_H_load,all_cell_ticks,pre_cap_hit_ticks,cap_hit_ticks;
    inline void before(const tide::Pool& p,const tide::DNA&,int stock,int cap){
        using namespace tide;
        const int cost0=upkeep(p),H_load=cost0-p.frac;
        assert(stock>0 && H_load>=0 && H_load<=66596);
        assert(p.n>16 || H_load<=1012);
        maint_rent+=cost0/2048;
        if(H_load>max_H_load)max_H_load=H_load;
        all_cell_ticks+=p.n;
        pre_cap_hit_ticks+=p.n==cap;
    }
    inline void after(const tide::Pool& p,int cap){cap_hit_ticks+=p.n==cap;}
    inline void done(const tide::Pool& p,tide::L rent,tide::L cell_ticks){
        static_assert(tide::SPLIT==10 && tide::AXON==1 && tide::TERMINAL==2);
        bonded_total=p.bonded;created_total=p.created;
        assert(rent==maint_rent+10LL*p.divisions-5LL*p.deaths+bonded_total+2*created_total);
        assert(p.deaths==p.recycled && cell_ticks==all_cell_ticks);
    }
};
static_assert(sizeof(Diagnostics)==7*sizeof(tide::L));
