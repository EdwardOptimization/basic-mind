// Deployment inputs: float sensors, local random stream, scalar progress.
// Pure reads advance only perception. A pair uses one draw, even if interrupted.
constexpr int BOUT_P=34;
struct PairState {
  F base[N][J]{}, best[N][J]{}, dw[N][J]{}, activity[K]{};
  int ticks=0, pairs=0, captures=0, returns=0, stops=0;
  bool minus=false;
  F sum=0, tilt=0, plus=0, ema=0, high=0, amplitude=0, calm=0;
};
struct Bout {
  F g[BOUT_P]{};
  bool full;
  int duration, evidence=0;
  F gate=0,up=0,sat=0,sigma=0,slow=0,peak=0;
  F drive[N]{},carry[N]{},level=0;
  Sensor sense;
  Latent latent;
  PairState s;
  Bout(const double *gene,int mode):full(mode==5){
    copy_n(gene,BOUT_P,g);
    duration=clamp(int(roundf(g[12])),40,150);
  }
  F read(int i,int j) const {return full?s.best[i][j]:s.base[i][j];}
  void clear(){for(int i=0;i<N;i++)fill_n(full?s.best[i]:s.base[i],J,0.f);}
  void check(const Bout &b)const{
    assert(!memcmp(&latent,&b.latent,sizeof latent) && !memcmp(&s,&b.s,sizeof s));
  }
  void draw(const F *noise,const F *a) {
    F gap=max(0.f,s.high-s.ema);
    s.calm=full?bound(soft(max(0.f,s.ema)/g[30])*expf(-gap/g[31])):0.f;
    s.amplitude=g[13]*(1-(1-g[32])*s.calm);
    F norm=1.e-16f;
    for(int i=0;i<N;i++){
      F r=g[17]+(1-g[17])*soft(g[16]*sense.response[i]);
      for(int j=0;j<J;j++){
        F h=j<K ? (a[j]>0?1.f:(s.activity[j]>g[19]?g[33]:0.f)) : j==K?g[20]:g[21];
        auto q=noise+N+J;
        F d=r*h*(noise[i]*noise[N+j]+q[i]*q[N+j]);
        s.dw[i][j]=d;
        norm+=d*d;
      }
    }
    F f=s.amplitude/sqrtf(norm);
    for(auto &row:s.dw) for(F &v:row)v*=f;
  }
  static F clip(F w){return clamp(w,-1.5f,1.5f);}
  void finish(F plus,F minus){
    F adv=soft(g[15]*(plus-minus));
    F win=max(plus,minus);
    F limit=s.high*g[27];
    bool back=full && win<limit-g[29];
    bool save=full && win>limit && adv!=0;
    // Weak pairs shrink the step. Ties never select either sign.
    F step=g[14]*adv*bound(1+g[26]*(win-s.ema));
    for(int i=0;i<N;i++)for(int j=0;j<J;j++){
      F &w=s.base[i][j],d=s.dw[i][j],&b=s.best[i][j];
      if(save)b=clip(w+(adv>0?d:-d));
      w=back?clip(w+g[28]*(b-w)):clip(w+step*d);
    }
    s.ema+=g[22]*(.5f*(plus+minus)-s.ema);
    s.high=save?win:limit;
    s.pairs++; s.captures+=save; s.returns+=back;
  }
  void action(const Net &net,const F *x,const F *noise,bool pure,F *u,F *base) {
    F h[H],y[N],z[3];
    net.actor(x,h,y);
    latent.encode(h,z,pure);
    sense.step(x,net,g,g[6]);
    up=x[3*N];
    // Directional tracking error. Only the previous noisy motor command,
    // proprioception and current noisy joint motion enter this recurrence.
    F total=0,mx=0;
    for(int i=0;i<N;i++){
      F d=drive[i];
      F shortfall=(1.32f*d+carry[i]-x[N+i])*(4*d)*bound((abs(d)-.14f)*10);
      total+=shortfall;mx=max(mx,shortfall);
      drive[i]=clamp(.68f*x[2*N+i]-x[i],-.25f,.25f);
      carry[i]=.12f*x[N+i];
    }
    F instant=total/N+.14f*mx;
    level+=(instant>=level?g[0]:min(1.f,g[6]*g[0]))*(instant-level);
    int hold=int(g[5]);
    evidence=up>g[7] && sense.level>.25f && level>=(gate>0?g[4]:g[3])?min(hold,evidence+1):0;
    gate=evidence==hold?clamp(4.f*level,.12f,1.f):0.f;
    for(int i=0;i<N;i++)u[i]=base[i]=tanhf(y[i]);
    if(gate>0){
      F a[K],sorted[K];
      for(int j=0;j<K;j++){
        F l=(j&1?-1:1)*x[D-3]+(j&2?-1:1)*x[D-2];
        F m=(j&4?-1:1)*z[0]+(j&8?-1:1)*z[1]+(__builtin_parity(j)?-1:1)*z[2];
        sorted[j]=a[j]=l+g[8]*m;
      }
      nth_element(sorted,sorted+4,sorted+K,greater<F>());
      F sum=.05f;
      for(int j=0;j<K;j++){
        a[j]=max(0.f,a[j]-sorted[4]);
        sum+=a[j]*a[j];
        if(!pure)s.activity[j]+=g[18]*(float(a[j]>0)-s.activity[j]);
      }
      if(!pure && !s.minus && !s.ticks)draw(noise,a);
      F scale=g[9]/sqrtf(sum);
      for(int i=0;i<N;i++){
        F b=0;
        for(int j=0;j<J;j++){
          F f=j<K?a[j]*scale:j==K?g[10]:g[11]*base[i];
          F w=pure?read(i,j):clip(s.base[i][j]+(s.minus?-s.dw[i][j]:s.dw[i][j]));
          b+=f*w;
        }
        u[i]=tanhf(y[i]+gate*b);
      }
    }
    net.predict(x,u,sense.ex);
  }
  void update(F v,bool learn){
    if(!learn || gate==0)return;
    sat=s.calm;sigma=s.amplitude;
    s.sum+=v;
    s.tilt+=max(0.f,g[23]-up);
    bool stop=up<g[25];
    if(++s.ticks>=duration || stop){
      F score=(s.sum-g[24]*s.tilt)/s.ticks-(stop?g[24]*(g[23]-up):0.f);
      if(s.minus)finish(s.plus,score);
      else s.plus=score;
      s.stops+=stop;
      s.minus=!s.minus;s.ticks=0;s.sum=s.tilt=0;
      slow=s.ema;peak=s.high;
    }
  }
};
