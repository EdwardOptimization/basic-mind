// Evaluator only. No environment type crosses tick(). Clocks are for observers,
// specified interventions, and the position of a moving physical source.
#include "match.hpp"
#include "baseline.hpp"
#include <openssl/sha.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdio>
#include <cassert>
#include <cstddef>
#include <omp.h>
using namespace tide;
constexpr int FORK=T/4, POINTS=17;
enum Treat {B, Deaf, Scramble, One, Uni, NoWire, NoDiff, Off, Random,
            LocalOff, Grey, Cycle, LateCycle, Relabel, ClearSpectrum, NoTeach, NoWireBirth, RateOff, MonoRef, LearnRef, LinearRef, LightRef, ShallowRef, ShortRef, OpticOff, ChemOff, SingleConeRef};
struct Trial {int seed,mode,n,focus,test,cap,orbit; DNA genome[4];};
enum Metrics {
    R,alive,steps,energy,soft,hard,acid,hurt,motor,rent,cracks,burst,
    births,deaths,formed,lost,count,links,peak,peak_edges,
    first_soft,first_hard,first_acid,first_cracks,first_burst,first_hurt,
    first_steps,first_contacts,all_contacts,hard_encounters,first_encounters,
    charge,spent_actions,travel,cell_ticks,wire_ticks,enabled,divide_mass,
    tracking,right,left,nright,nleft,ntrack,command_cross,mirror_count,aligned,
    alpha_sum,readout_entropy_q20,body_bytes,scalar_count,
    tint,hotwire,actuated,drive_change,last_w0,last_w1,last_w2,
    first_meal_tick,terminal_cells,last_link_count,early_spectral_response,late_spectral_response,early_views,late_views,
    sweet,sour,first_sweet,first_sour,slip,scald,first_scald,external_ticks,external_end,
    formed_external,lost_external,assembly,coexist_ticks,mature_ticks,highrate_ticks,lowrate_ticks,signals,suffix_signal,nonzero_sources,early_rupture,late_rupture,
    pre_taste_hard,pre_taste_acid,shell_after_taste,first_probe,first_open,first_rupture,
    on_hard,first_exposure,other_without_motor,coverage_ticks,coverage_peak,full_light_ticks,full_muscle_ticks,three_colors,life_after_acid,hard_after_acid,post_sour,first_sour_at,after_sour_burst,first_spectrum_time,soft_heat,probe0,probe1,probe2,probe3,probe4,initial_sheet,graph_steps,graph_users,graph_three,graph_neurons,graph_all,
    graph_reversals,graph_sufficient,graph_acid,graph_food,graph_weight_pairs,warning_count,warning_action,warning_in,warning_out,warning_reversed,warning_after,warning_omit,
    warning_changed,warning_peak_covered,warning_triplet,warning_high_contrast,warning_rupture_four,warning_observed_four,
    warning_delta,warning_trace_peak,warning_trace_tail,warning_contrast_measured,reclaimed,stable_samples,
    aff_links,aff_plastic,internal_links,internal_eligible,internal_plastic,internal_mu_change,output_eligible,output_plastic,
    sour_signs,sour_flips,sour_changed_outward,sour_reversal_without,light_low,light_middle,light_high,
    light_low_out,light_middle_out,light_high_out,early_35_N,early_35_triple,ca_delivered,ca_suffix,ca_motor,ca_delta,fast,fresh,speed_only,first_fast,first_fresh,first_speed_only,CostColumns
};
struct Report {
    L x[CostColumns];
    int timeline[POINTS][6]; // active, cell count, edge count, energy, absorbed soft, opened shells
    int rates[512], mature[512], cells[512*M];
    unsigned char prefix[32],final[32],physical[32],midpoint[32];
};
void permute(int *p,int count,U key){
    for(int j=0;j<count;j++)p[j]=j;
    for(int j=count-1;j>0;j--)std::swap(p[j],p[roll(key)%(j+1)]);
}
void perturb(Sense& s,int test,U seed,int t,const Wiring& wire){
    if(test==OpticOff)for(int j=0;j<3;j++)for(int k=0;k<K;k++)s.x[j][k]=0;
    if(test==ChemOff)for(int j=3;j<4;j++)for(int k=0;k<K;k++)s.x[j][k]=0;
    if(test==Deaf && t>=FORK){s=Sense{};return;}
    if((test==Scramble&&t>=FORK)||test==Relabel){
        Sense a=s;
        int pi[D*K];if(test==Scramble)permute(pi,D*K,mix(seed+U(t)*99017));
        for(int j=0;j<D*K;j++){
            int q=test==Scramble?pi[j]:wire.in[j];
            s.x[q/K][q%K]=a.x[j/K][j%K];
        }
    }
    if(test==Cycle || (test==LateCycle&&t>=T/2) || test==Grey){
        int p[3]={1,2,0};
        if(test==Cycle)permute(p,3,mix(seed+U(t)*8321));
        for(int j=0;j<K;j++){
            I orig[3]={s.x[0][j],s.x[1][j],s.x[2][j]};
            for(int c=0;c<3;c++)s.x[c][j]=test==Grey?(orig[0]+orig[1]+orig[2])/3:orig[p[c]];
        }
    }
}
int cut_of(int x){
    if(x==One||x==Uni)return Single;
    if(x==RateOff)return StopRate;
    if(x==NoWire||x==NoWireBirth)return Isolate;
    if(x==NoDiff)return Synchronize;
    if(x==Off)return Fixed;
    if(x==LocalOff)return NoMod;
    return Intact;
}
double entropy(const Pool& p,const DNA& g,int de,int cut){
    double vol[CAP]={},total=0,H=0;
    for(int i=0;i<p.n;i++){
        auto& z=p.z[i];
        if(z.no){
            int a[M]={},m=0,u[M];
            Edge e=z.out;
            for(int j=0;j<M;j++)u[j]=z.s[j];
            send(e,g.x,u,z.activity,0,bound(de-p.flow_ema/32,2048),z.dend,Fixed,a,m);
            for(int k=0;k<M;k++)vol[i]+=ab(a[k]);
        }
        total+=vol[i];
    }
    for(int i=0;i<p.n;i++)if(vol[i]>0){double a=vol[i]/total;H-=a*log2(a);}
    return H;
}
// The emitter is above the surface. It neither feeds nor collides. Constant
// angular speed is independent of any action, and visibility obeys the same law.
V beacon(int t,U seed){
    double a=(mix(seed)%1024)/1024.0+(seed&1?1:-1)*t/(184.+mix(seed+1)%61);
    return {3200+int(2260*cos(6.283185307179586*a)),3200+int(2260*sin(6.283185307179586*a))};
}
// Read-only same opportunity assay. A saved body sees one source in the
// same place, changing only wavelength. Never stepped back into the world.
int preference(const Pool& p,const DNA& g,const Scene& s,int stock,int cut){
    int score=0;
    for(int q=0;q<8;q++)for(int m=0;m<3;m++){
        Pool a=p;int b=0;Sense f{};
        Scene clone{};clone.n=1;clone.count=1;clone.a[0].p={3200,3200};
        clone.m[0]={clone.a[0].p+scale(unit(2*q),430,256),119,SHELL,0,0,0,0,160};
        clone.tint[0]=s.tint[m];clone.photons=s.photons;
        Patch lag{};see(clone,0,lag,f);
        V v{};
        for(int t=0;t<6;t++)v=thrust(tick(a,g,f,a.flow_ema/32-a.internal_cost,stock,CAP,cut,b));
        score+=(m?-1:2)*dot(v,unit(2*q))/256;
    }
    return score;
}
// Audit-only reverse reachability. The bits mark cells, not sensory codes.
// No path information is made available to the animal.
void paths(const Pool& h,const Scene& s,int cut,L* x){
    U connected=0;
    for(int j=0;j<h.n;j++)if(h.z[j].no)connected|=1u<<j;
    U frontier=connected;
    while(frontier&&cut!=Isolate){
        int j=__builtin_ctz(frontier);frontier&=frontier-1;
        const Cell& c=h.z[j];
        for(int l=0;l<c.degree;l++){
            U bit=1u<<c.in[l].src;
            frontier|=bit&~connected;
            connected|=bit;
        }
    }
    int level[3]={},count[3]={};
    ++x[graph_steps];x[graph_neurons]+=__builtin_popcount(connected);
    for(int j=0;j<h.n;j++){
        const Cell& c=h.z[j];
        if(!c.na||c.aff.src>=12)continue;
        x[graph_all]++;
        if(!(connected&(1u<<j)))continue;
        int t=c.aff.src/4;
        x[graph_users]++;level[t]+=c.aff.w;count[t]++;
    }
    if(count[0]&&count[1]&&count[2]){
        ++x[graph_three];
        int w=level[s.tint[0]]/count[s.tint[0]];
        int a=level[s.tint[1]]/count[s.tint[1]],b=level[s.tint[2]]/count[s.tint[2]];
        x[graph_food]+=2*w;x[graph_acid]+=a+b;x[graph_weight_pairs]+=2;
        x[graph_reversals]+=w>0&&a<0&&b<0;
        x[graph_sufficient]+=w>a&&w>b;
    }
}
void shoot(const Trial& job,Report& rep){
    constexpr int bands=T/(POINTS-1);
    int r=job.focus,test=job.test,cut=cut_of(test);
    U key=mix(U(job.seed)^0x8e4932aaU),wire=mix(key+11);
    Scene s{};create(s,{job.seed,job.mode,0,0},job.n);
    if(job.orbit){s.count=0;s.nr=0;}
    Pool p[4]{};Patch film[4]{};
    for(int j=0;j<s.n;j++)germ(p[j],birthkey(key,j));
    Animal& a=s.a[r];Pool& h=p[r];L* x=rep.x;
    x[initial_sheet]=h.z[0].aff.src;x[tint]=s.tint[2];x[hotwire]=s.tint[0];x[peak]=1;
    auto view=[&](int i){
        int *k=rep.timeline[i];int ok=a.e>0;
        k[0]=ok;k[1]=h.n*ok;k[2]=(h.bonded-h.pruned)*ok;k[3]=a.e;k[4]=a.soft;k[5]=a.hard;
    };
    view(0);
    bool diagnose=(!job.orbit&&job.seed<1052000000&&(test==B||test==Off||test==LateCycle||test==Cycle||test==Grey));
    if(diagnose)x[probe0]=preference(h,job.genome[r],s,a.e,cut);
    Wiring map{};int inputs[K*D],outputs[MUS];permute(inputs,K*D,mix(wire));permute(outputs,MUS,mix(wire+1));
    for(int j=0;j<K*D;j++)map.in[j]=inputs[j];
    for(int j=0;j<MUS;j++)map.out[j]=outputs[j];
    SHA256_CTX ph;SHA256_Init(&ph);
    SHA256_CTX hash;SHA256_Init(&hash);
    bool reference=(test>=MonoRef && test<=ShortRef)||test==SingleConeRef;Probe ctrl{};Online policy{};policy.random=wire;
    V prior{};int in_contact=0;
    // Descriptive only. A probe holds no pointers into the live policy.
    int tasted=-1,warning_at=-100,incidence=0;
    V tasted_position{},toward{};int hue=-1,brightness=0,omit=0;
    for(int t=0;t<T;t++){
        cut=(test==NoWire && t<FORK)?Intact:cut_of(test);
        int pay[4]={}; V u[4]={};V source=job.orbit?beacon(t,key):V{};
        Sense sensed{};V pos0=a.p;
        int prev=a.cracks,old=a.e;
        int pre_taste=a.taste,pre_sour=a.sour,pre_hard=a.hard,pre_acid=a.acid;
        for(int i=0;i<s.n;i++)if(s.a[i].e){
            Animal& b=s.a[i];
            Sense f;Patch oldfilm=film[i];
            if(job.orbit){s.m[0]={source,0,SHELL,0,0,0,0,160};s.count=1;}
            see(s,i,film[i],f);
            if(job.orbit)s.count=0;
            if(i==r && reference){
                int kinds[]={Mono,Learn,Bandit,LightOnly,Shallow,ShortMemory};
                if(test==SingleConeRef)f=one_cone(f,s.tint[0]);
                Motor action=test==LinearRef?policy.act(f,b.flow):ctrl.act(f,b.flow,test==SingleConeRef?SingleCone:kinds[test-MonoRef]);
                pay[i]=4;u[i]=thrust(action);sensed=f;continue;
            }
            if(i==r){
                perturb(f,test,wire,t,map);sensed=f;
                if(test==ClearSpectrum){
                    for(int j=0;j<h.n;j++)if(h.z[j].na){
                        Edge& e=h.z[j].aff;if(e.src<12)e={e.src};
                    }
                }
                if(t%8==0)paths(h,s,cut,x);
                x[external_ticks]+=peripheral(h);
                const int ports=4*__builtin_popcount(h.sensory&4095u);
                int seen=0;
                for(int v=0;v<3;v++)seen+=!!(h.sensory&(15u<<(v*4)));
                x[three_colors]+=seen==3;
                if(t==35){x[early_35_N]=h.n;x[early_35_triple]=seen==3;}
                x[coverage_peak]=std::max(x[coverage_peak],L(ports));
                x[coverage_ticks]+=__builtin_popcount(h.sensory)==24&&h.muscular==1;
                x[full_light_ticks]+=ports==48;
                x[full_muscle_ticks]+=h.muscular!=0;
                if(seen==3 && !x[first_spectrum_time])x[first_spectrum_time]=t+1;
                if(pre_acid)x[life_after_acid]++;
                if(pre_sour)x[post_sour]++;
                x[cell_ticks]+=h.n;x[wire_ticks]+=h.bonded-h.pruned;
                int sig=bound((test==NoTeach?h.flow_ema/32-h.internal_cost:b.flow)+h.internal_cost-h.flow_ema/32,2048),echo=0;
                for(int k=0;k<MUS;k++)echo+=h.copy.lane[k];
                echo/=MUS;
                Pool gap;gap.n=h.n;memcpy(gap.z,h.z,h.n*sizeof(Cell));exchange(gap,cut);
                if(cut!=Isolate)for(int j=0;j<h.n;j++){
                    const Cell& c=h.z[j];
                    for(int l=0;l<c.degree;l++){
                        Edge e=c.in[l];int u[M]={},m=0,pre[M],a0=0;
                        for(int k=0;k<M;k++){pre[k]=h.z[e.src].s[k];a0+=ab(pre[k]);}
                        send(e,job.genome[i].x,pre,c.activity,echo,sig,c.dend,cut,u,m,(1<<20)/(gap.z[j].last_ca+36));
                        int active=(u[0]||u[1]||u[2]||u[3]||m);
                        x[nonzero_sources]+=a0!=0;
                        x[signals]+=active;x[suffix_signal]+=t>=FORK&&active;
                    }
                }
                for(int j=0;j<h.n;j++){
                    // Compare the incoming gap peak with this same cell's private
                    // prior peak, before the current chemical integration.
                    int raised=gap.z[j].last_ca-h.z[j].ca_max;
                    assert(raised>=0);
                    if(cut==Isolate||h.n==1)assert(raised==0);
                    x[ca_delta]+=raised;
                    x[ca_delivered]+=raised>0;
                    x[ca_suffix]+=t>=FORK && raised>0;
                    x[ca_motor]+=h.z[j].no && raised>0;
                    x[other_without_motor]+=h.z[j].no==0;
                    const auto& c=h.z[j];auto g=job.genome[i].x;
                    // Counterfactual before this step's integrations and births.
                    int level=bound((b.e-BIRTH)/32,1024);
                    int q=pos(g[48]/9+82-(178+g[49]/10)*h.n/18+
                       (87+g[52]/11)*pos(level)/1024+(g[50]*c.activity+g[51]*sig+
                       g[52]*level+g[53]*c.noise)/4096);
                    q=q*lo(1024,pos(b.e-upkeep(h)/256-BIRTH*81/100)/6)/1024;x[enabled]+=q>0;x[divide_mass]+=q;
                }
                if(job.orbit && t>=FORK && t%4==0 && test==B){
                    // Snapshot test. Reflect the physical source about the current body.
                    // The counterfactual sampler is local and does not advance the arena.
                    V diff=limit(source-b.p,lo(900,lo(lo(b.p.x,BOX-b.p.x),lo(b.p.y,BOX-b.p.y))));
                    V alternatives[2];
                    for(int k=0;k<2;k++){
                        Sense qf;Patch qpatch=oldfilm;Pool copy=h;int cost=0;
                        s.count=1;s.m[0].p=k?b.p-diff:b.p+diff;
                        see(s,i,qpatch,qf);s.count=0;
                        alternatives[k]=thrust(tick(copy,job.genome[i],qf,b.flow,b.e,job.cap,cut,cost));
                    }
                    s.m[0].p=source;
                    x[command_cross]+=dot(alternatives[0]-alternatives[1],diff)/hi(1,norm(diff));
                    x[mirror_count]++;
                }
            }
            V substituted{}, field{};
            if(i==r && (test==B || test==Off) && !job.orbit && t%4==0){
                // A diagnostic copy. Neither the identity of the material nor any
                // observer state is available to the actual controller.
                Sense ff=f;
                for(int k=0;k<K;k++){
                    I &bright=ff.x[s.tint[0]][k],&other=ff.x[s.tint[1]][k];
                    field=field+scale(unit(k),bright-other,256);
                    std::swap(bright,other);
                }
                if(norm2(field)>0){
                    Pool copy=h;int bill;
                    substituted=thrust(tick(copy,job.genome[i],ff,b.flow,b.e,job.cap,cut,bill));
                }
            }
            // Replay only the next motor command on a disposable pool with
            // the -550 mucus flux removed. No intervention on the real body.
            if(i==r&&t==warning_at+1){
                Pool off=h;int cost=0;
                V uf=thrust(tick(off,job.genome[r],f,b.flow+550,b.e,job.cap,cut,cost));
                omit=dot(toward,uf)/1024;x[warning_omit]+=omit;
                x[warning_action]++;
            }
            bool watch=i==r && test==B && !job.orbit;
            Pool was;
            if(watch)was=h;
            int book=upkeep(p[i]);
            Motor v=tick(p[i],job.genome[i],f,(i==r&&test==NoTeach)?-h.internal_cost:b.flow,b.e,
                i==r?job.cap:CAP,i==r?cut:Intact,pay[i],(i==r&&test==Relabel)?&map:nullptr);
            if(i==r){
                x[assembly]+=pay[i]-book/256;
                if(watch&&was.divisions==h.divisions&&was.deaths==h.deaths&&was.bonded==h.bonded&&was.pruned==h.pruned){
                    ++x[stable_samples];
                    for(int l=0;l<h.n;l++){
                        const Cell &c=h.z[l], &z=was.z[l];
                        if(c.no){x[output_eligible]+=z.out.trace!=0;x[output_plastic]+=c.out.w!=z.out.w;}
                        if(c.na){
                            x[aff_links]++;x[aff_plastic]+=c.aff.w!=z.aff.w;
                            if(t==warning_at+1 && c.aff.src/4==hue){
                                int g0=44+job.genome[i].x[0]/2;
                                x[sour_signs]+=g0+z.aff.w/16>0;
                                x[sour_flips]+=(g0+z.aff.w/16>0 && g0+c.aff.w/16<0);
                            }
                        }
                        for(int n=0;n<c.degree;n++){
                            x[internal_links]++;x[internal_eligible]+=z.in[n].trace!=0;
                            x[internal_plastic]+=z.in[n].w!=c.in[n].w;
                            x[internal_mu_change]+=z.in[n].mu!=c.in[n].mu;
                        }
                    }
                }
                if(test==Relabel){
                    Motor tmp=v;
                    for(int j=0;j<MUS;j++)v.lane[j]=tmp.lane[map.out[j]];
                }
            }
            u[i]=thrust(v);
            if(norm2(field)>0){
                x[early_spectral_response+(t>=T/2)]+=dot(u[i]-substituted,field)/hi(1,norm(field));
                x[early_views+(t>=T/2)]++;
            }
        }
        if(old){
            x[actuated]+=norm(u[r]);x[drive_change]+=norm(u[r]-prior);prior=u[r];
            if(t>=FORK&&job.orbit){
                V d=source-a.p;int v=dot(d,u[r])/hi(1,norm(d));
                x[tracking]+=v;x[aligned]+=v>0;
                x[right]+=d.x>=0?u[r].x:0;x[left]+=d.x<0?-u[r].x:0;
                x[nright]+=d.x>=0;x[nleft]+=d.x<0;x[ntrack]++;
            }
        }
        if(old&&t==warning_at+1){
            int after=dot(toward,u[r])/1024;
            x[warning_after]+=after;
            x[sour_changed_outward]+=after<0&&omit>=0;
            x[sour_reversal_without]+=incidence>0&&omit<0;
            x[light_low+brightness]++;x[light_low_out+brightness]+=after<0;
            x[warning_out]+=after<0;
            x[warning_in]+=incidence>0;
            x[warning_reversed]+=incidence>0&&after<0;
            x[warning_changed]+=x[warning_omit]-x[warning_after]!=x[warning_delta];
            x[warning_delta]=x[warning_omit]-x[warning_after];
        }
        advance(s,u,pay);
        if(old && test==B && !job.orbit){
            if(tasted>=0&&t>warning_at&&t<=warning_at+4){
                if(norm2(s.m[tasted].p-tasted_position))tasted=-1;
                else if(s.m[tasted].rest){
                    if(a.acid>pre_acid){
                        x[warning_rupture_four]++;x[warning_observed_four]++;
                    }
                    tasted=-1;
                }else if(t==warning_at+4){x[warning_observed_four]++;tasted=-1;}
            }
            if(a.sour>pre_sour){
                int j0=-1,ns=0;
                for(int j=0;j<s.count;j++)if(s.m[j].kind>=ACID&&s.m[j].coat==16){
                    j0=j;ns++;
                }
                // Avoid ambiguous simultaneous samples, overlapping 4-step
                // windows and censored pre-rupture attribution in the field.
                if(ns==1 && a.sour==pre_sour+1 && t>warning_at+4 && !s.m[j0].rest){
                    tasted=j0;tasted_position=s.m[j0].p;warning_at=t;x[warning_count]++;
                    V d=s.m[j0].p-a.p;toward=scale(d,1024,hi(1,norm(d)));
                    incidence=dot(toward,u[r])/1024;
                    int hot=s.tint[s.m[j0].kind-1],n[3]={},tr[3]={};
                    for(int j=0;j<h.n;j++)if(h.z[j].na&&h.z[j].aff.src<12){
                        int k=h.z[j].aff.src/4;n[k]++;tr[k]+=ab(h.z[j].aff.trace);
                    }
                    hue=hot;brightness=lo(2,(s.m[j0].lum-64)/64);
                    x[warning_peak_covered]+=n[hot]!=0;
                    if(n[0]&&n[1]&&n[2]){
                        x[warning_triplet]++;
                        int z=tr[hot]*256/n[hot],q=0;
                        for(int j=0;j<3;j++)if(j!=hot)q+=tr[j]*128/n[j];
                        x[warning_trace_peak]+=z;x[warning_trace_tail]+=q;
                        x[warning_high_contrast]+=z>q*20;
                        x[warning_contrast_measured]+=z+q>0;
                    }
                }
            }
        }
        if(old){
            if((a.sour>pre_sour || a.taste>pre_taste)&& !x[first_probe])x[first_probe]=t+1;
            if(a.hard>pre_hard){
                if(!x[first_open])x[first_open]=t+1;
                x[pre_taste_hard]+=pre_taste==0;
                x[shell_after_taste]+=pre_taste>0;
                x[hard_after_acid]+=pre_acid>0;
            }
            if(a.sour>pre_sour && !x[first_sour_at])x[first_sour_at]=t+1;
            if(a.acid>pre_acid){
                x[after_sour_burst]+=pre_sour>0;
                if(!x[first_rupture])x[first_rupture]=t+1;
                x[pre_taste_acid]+=pre_sour==0;
                x[early_rupture+(t>=T/2)]=1;
            }
            x[on_hard]+=pre_hard>0;
            if(!x[first_exposure] && (a.cracks>prev||a.taste>pre_taste||a.sour>pre_sour||a.acid>pre_acid))x[first_exposure]=t+1;
            x[travel]+=norm(a.p-pos0);x[spent_actions]+=norm2(u[r])>0;
            int hit=(a.cracks>prev);x[all_contacts]+=hit;
            x[hard_encounters]+=hit&&!in_contact;in_contact=hit;
            if(!x[first_meal_tick]&&(a.soft||a.hard))x[first_meal_tick]=t+1;
            x[peak]=std::max(x[peak],L(h.n));x[peak_edges]=std::max(x[peak_edges],L(h.bonded-h.pruned));
            
            if(!reference)for(int j=0;j<h.n;j++){
                int mean=0;
                for(int k=0;k<M;k++){
                    int w=h.z[j].alpha[k];rep.rates[w]++;x[alpha_sum]+=w;mean+=w;
                    if(t>=T*3/4)rep.mature[w]++;
                }
                if(t>=T*3/4)rep.cells[mean]++;
                
            }
        }
        if(old && !reference && t>=T*3/4){
            int hi_a=0,lo_a=512*M;
            for(int j=0;j<h.n;j++){
                int avg=0;
                for(int k=0;k<M;k++)avg+=h.z[j].alpha[k];
                hi_a=hi(hi_a,avg);lo_a=lo(lo_a,avg);
            }
            x[mature_ticks]++;
            x[highrate_ticks]+=hi_a>256*M;
            x[lowrate_ticks]+=lo_a<=10;
            x[coexist_ticks]+=hi_a>256*M && lo_a<=10;
        }
        if(diagnose&&(t+1)%192==0&&a.e)x[probe0+(t+1)/192]=preference(h,job.genome[r],s,a.e,cut);
        if((t+1)%bands==0)view((t+1)/bands);
        if(t+1==T/2){
            x[first_fast]=a.fast;x[first_fresh]=a.fresh;x[first_speed_only]=a.speed_only;x[first_soft]=a.soft;x[first_hard]=a.hard;x[first_acid]=a.acid;x[first_cracks]=a.cracks;
            x[first_burst]=a.failed;x[first_hurt]=a.hurt;x[first_steps]=a.aliveTicks;x[first_sweet]=a.taste;x[first_sour]=a.sour;x[first_scald]=a.scald;
            x[first_contacts]=x[all_contacts];x[first_encounters]=x[hard_encounters];
        }
        SHA256_Update(&ph,&s,sizeof(s));SHA256_Update(&ph,u,sizeof(u));
        // Chain the physical transcript through the SHA-256 state. No
        // scene is processed twice; include pending bytes as well as h.
        SHA256_Update(&hash,ph.h,sizeof(ph.h));
        SHA256_Update(&hash,ph.data,ph.num);
        SHA256_Update(&hash,film,sizeof(film));SHA256_Update(&hash,&sensed,sizeof(sensed));
        for(int j=0;j<s.n;j++){
            SHA256_Update(&hash,&p[j].copy,sizeof(Pool)-CAP*sizeof(Cell));
            if(t+1==T)SHA256_Update(&hash,p[j].z,sizeof(p[j].z));
            else if(s.a[j].e || s.a[j].aliveTicks==t+1){
                for(int l=0;l<p[j].n;l++){
                    auto& c=p[j].z[l];
                    SHA256_Update(&hash,&c,offsetof(Cell,in)+c.degree*sizeof(Edge));
                }
            }
        }
        if(reference)SHA256_Update(&hash,&ctrl,sizeof(ctrl));
        if(test==LinearRef)SHA256_Update(&hash,&policy,sizeof(policy));
        if(t+1==T/2){SHA256_CTX tmp=hash;SHA256_Final(rep.midpoint,&tmp);}
        if(t+1==FORK){SHA256_CTX tmp=hash;SHA256_Final(rep.prefix,&tmp);}
    }
    SHA256_Final(rep.final,&hash);SHA256_Final(rep.physical,&ph);
    x[R]=pos(a.e-BIRTH);x[alive]=a.e>0;x[steps]=a.aliveTicks;x[energy]=a.e;
    x[fast]=a.fast;x[fresh]=a.fresh;x[speed_only]=a.speed_only;x[soft_heat]=a.soft*UNIT;x[soft]=a.soft;x[hard]=a.hard;x[acid]=a.acid;x[hurt]=a.hurt;x[motor]=a.motor;x[rent]=a.rent;
    x[cracks]=a.cracks;x[burst]=a.failed;
    x[reclaimed]=h.recycled;x[births]=h.divisions;x[deaths]=h.deaths;x[formed]=h.bonded;x[lost]=h.pruned;
    x[count]=h.n;x[links]=h.bonded-h.pruned;
    x[charge]=reference?0:a.rent-(CELL_RENT*x[cell_ticks]+4*INTERNAL_RENT*x[wire_ticks]+PERIPH_RENT*x[external_ticks])/256;
    x[readout_entropy_q20]=llround(entropy(h,job.genome[r],a.flow,cut)*1048576.);
    x[external_end]=8+h.created-h.lost;x[formed_external]=h.created;x[lost_external]=h.lost;
    x[sweet]=a.taste;x[sour]=a.sour;x[slip]=a.slips;x[scald]=a.scald;
    int arcs=0,ext=0,endplates=0;
    L color[3]={};
    for(int j=0;j<h.n;j++){
        const Cell &c=h.z[j];
        arcs+=c.degree;ext+=c.na+c.no;endplates+=c.no;
        if(c.na){
            const Edge &e=c.aff;
            for(int k=0;k<3;k++)if(e.src/4==s.tint[k])color[k]+=e.w;
        }
    }
    assert(endplates==4||!a.e);
    assert(ext==x[external_end] && arcs==x[links] && x[charge]==x[assembly]);
    for(int k=0;k<3;k++)x[last_w0+k]=color[k];
    x[body_bytes]=sizeof(Pool)-CAP*sizeof(Cell)+48*h.n+12*(ext/4+arcs);
    x[scalar_count]=18+24*h.n+6*(ext/4+arcs);
    if(reference){assert(x[rent]==4*x[steps]);x[body_bytes]=x[scalar_count]=x[external_end]=0;}
    x[terminal_cells]=h.n*(a.e>0);x[last_link_count]=x[links]*(a.e>0);
}
extern "C" int sizes(int* shape){
    shape[0]=sizeof(Trial);shape[1]=sizeof(Report);shape[2]=sizeof(DNA);
    shape[3]=CostColumns;shape[4]=sizeof(Pool);shape[5]=sizeof(Cell);shape[6]=sizeof(Edge);
    return 0;
}
extern "C" int examine(const Trial* cases,Report* out,int n,int workers){
    omp_set_dynamic(0);
    int actual=0;
    #pragma omp parallel num_threads(workers)
    {
        #pragma omp single
        actual=omp_get_num_threads();
        #pragma omp for schedule(dynamic,8)
        for(int i=0;i<n;i++){
            out[i]=Report{};
            shoot(cases[i],out[i]);
        }
    }
    return actual;
}
