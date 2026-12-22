#pragma once
#include "brain.hpp"
#include "world.hpp"
#include <openssl/sha.h>
using namespace infant;
static_assert(mjVERSION_HEADER == 4002000 && sizeof(float) == 4);
#ifdef NDEBUG
#error assertions required
#endif
constexpr double rr = .1225;
double sq(const Z &a, const Z &b = {}) {
  double d = 0;
  for (int k = 0; k < 3; k++)
    d += (a[k] - b[k]) * (a[k] - b[k]);
  return d;
}
Z instant(const F *y) { return {y[7] / .20, y[8] / .20, y[6] / .80}; }
Z finish(Z z) {
  for (auto &x : z)
    x /= 50;
  double r = sqrt(sq(z));
  if (r > 3)
    for (auto &x : z)
      x *= 3 / r;
  return z;
}
struct Atlas {
  Z c[24]{};
  double V = 0;
  int size = 1;
  double nearest(const Z &z) const {
    double x = sq(z, c[0]);
    for (int j = 1; j < size; j++)
      x = min(x, sq(z, c[j]));
    return x;
  }
  void volume() {
    Z mean{};
    for (int k = 0; k < size; k++)
      for (int i = 0; i < 3; i++)
        mean[i] += c[k][i];
    for (auto &x : mean)
      x /= size;
    double L[3][3]{};
    V = 0;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j <= i; j++) {
        double x = 0;
        for (int k = 0; k < size; k++)
          x += (c[k][i] - mean[i]) * (c[k][j] - mean[j]);
        x = x / (size * rr) + (i == j);
        for (int k = 0; k < j; k++)
          x -= L[i][k] * L[j][k];
        if (i == j) {
          assert(x > 0);
          L[i][j] = sqrt(x);
          V += log2(L[i][j]);
        } else
          L[i][j] = x / L[j][j];
      }
  }
  void update(const Z &z, bool up) {
    if (up && size < 24 && nearest(z) > rr) {
      c[size++] = z;
      volume();
    }
  }
};
constexpr int masks[] = {10, 160, 0, 40, 170};
mjModel *load(const char *path, int n) {
  char e[2048]{};
  mjModel *m = mj_loadXML(path, nullptr, e, sizeof e);
  if (!m)
    fprintf(stderr, "%s\n", e);
  assert(m && m->nu == n && m->opt.timestep == .005 &&
         m->opt.cone == mjCONE_ELLIPTIC && m->opt.iterations == 12 &&
         m->opt.solver == mjSOL_NEWTON && mj_version() == mjVERSION_HEADER);
  return m;
}
struct Life {
  World w;
  Brain b;
  Atlas atlas;
  int arm, field, mask = 0;

  double torque = 0;
  Life(mjModel *m, const float *g, int a, int f, int capacity)
      : w(mj_copyModel(nullptr, m), nullptr), b(w.N,g,a,capacity), arm(a), field(f) {
    assert(b.active==(a<2?8:0) && b.first_step && !b.Vprev);
    for(int k=0;k<b.cap;k++)assert(!b.h[k][0]&&!b.h[k][1]&&!b.value[k]);
    for (auto &ch : b.a)
      for (auto &s : ch.syn)
        assert(!s.w && !s.s1 && !s.s2 && !s.lag && !s.e);
  }
  void injury(int sec, bool calm = false) {
    bool injured = !calm && sec >= 60 && sec < 300;
    mask = injured ? masks[field] : 0;
    for (int i = 0; i < w.N; i++) {
      double kp = injured && field == 2 && (i & 1) ? 16 * .30 : 16;
      w.m->actuator_gainprm[mjNGAIN * i] = kp;
      w.m->actuator_biasprm[mjNBIAS * i + 1] = -kp;
    }
  }
};
const char *paths[] = {"raw/quad.xml", "raw/crawler.xml", "raw/hex12.xml"};
mjModel *model(int f) {
  static mjModel *q = load(paths[0], 8), *c = load(paths[1], 6);
  if (f < 4)
    return f == 3 ? c : q;
  static mjModel *h = load(paths[2], 12);
  return h;
}
struct Record {
  double z[3], up, rho, V, M, var, front, idx, drive, cmd[3], rho_cmd, min_ss, min_top;
  double E, Vt, atp, abs_td, col, remodel, norm_V, dither, beta;
  double dq_mean, dq_abs, dq_sq, dq_end[12];
  double post,xi,sigma,below,above,min_sigma,max_sigma;
  double absV,blindTD,absMod,blindMod,action2,active,remodel_total;
};
static_assert(sizeof(Record) == 55 * 8);
void complete(const Life &l, int seconds, int injured) {
  assert(l.w.steps == seconds * 200 && l.torque == 0);
  assert(l.w.checks == injured * 200 * __builtin_popcount(masks[l.field]));
  for (auto &warn : l.w.d->warning)
    assert(!warn.number);
}
void same(const Brain &x, const Brain &y) {
  assert(!memcmp(x.value,y.value,sizeof(x.value)));
  for (int j = 0; j < x.n; j++)
    assert(!memcmp(x.a[j].syn, y.a[j].syn, sizeof(x.a[j].syn)));
}
// Measurement only. Runs after the timed action and never feeds back.
struct Audit {
  double lo=1, peaklo=1, sum=0, peak=0;
  int dual=0, silent=0;
  void observe(const Brain &b, const Brain &prev){
    double total=0, ss=0, mx=0;
    int count=0;
    assert(b.active>=1 && b.active<=b.cap);
    for(int k=0;k<b.cap;k++){
      double p=b.mu[k];
      assert(p>=0 && p<=1);
      if(k>=b.active){
        assert(!p && !b.h[k][0] && !b.h[k][1] && !b.beta[k]);
        for(double v:b.center[k]) assert(!v);
        assert(!b.value[k]&&!b.feat[2*k]&&!b.feat[2*k+1]);
        for(auto &c:b.a)for(int j=2*k;j<2*k+2;j++){
          const auto &s=c.syn[j];
          assert(!s.w&&!s.s1&&!s.s2&&!s.e&&!s.lag);
        }
      }
      total+=p; mx=max(mx,p); ss+=p*p; count+=(p>0);
    }
    assert(abs(total-1)<1e-12);
    assert(count>0 && count<=b.active);
    dual+=count==2;
    silent+=(b.active-count)*2*b.n;
    lo=min(lo,ss); peaklo=min(peaklo,mx); sum+=ss; peak+=mx;
  }
};
struct Trace{
  SHA256_CTX hash;
  Trace(){assert(SHA256_Init(&hash));}
  void tick(const World &w,const F *x,const F *u){
    assert(SHA256_Update(&hash,x,w.D*sizeof(F)));
    assert(SHA256_Update(&hash,u,w.N*sizeof(F)));
    assert(SHA256_Update(&hash,w.d->qpos,w.m->nq*sizeof(mjtNum)));
    assert(SHA256_Update(&hash,w.d->qvel,w.m->nv*sizeof(mjtNum)));
  }
  void finish(unsigned char *dest){assert(SHA256_Final(dest,&hash));}
};
// Environment boundary. No normalized command or external reward passed into SelfEst.
Z sensory(const Z &z){return {.2*z[0],.2*z[1],.8*z[2]};}
void probes(const Life &parent, const double *noise, const double *wind,
            const double *goals, double *out, double *timing,unsigned char *sha) {
  for (int kind = 0; kind < 3; kind++) {
    Trace trace;
    Life l = parent;
    auto &w = l.w;
    if (kind == 1) {
      w.goals = goals;
      w.spawn();
    }
    Audit audit;
    double progress = 0;
    int count = kind == 1 ? 60 : (kind == 2 ? 12 : 24);
    for (int sec = 0; sec < count; sec++) {
      if (sec == 30)
        l.injury(300);
      int i = sec / 4;
      Z target{}, sum{};
      if (kind != 1) {
        if (kind == 2)
          target[0] = 1 - i;
        else
          target[i / 2] = i % 2 ? -1 : 1;
        if (sec % 4 == 0)
          w.sublow = 1;
      }
      for (int t = 0; t < 50; t++) {
        F x[50], u[12];
        double a[12];
        auto eps = noise + 62 * (sec * 50 + t);
        w.obs(x, eps);
        if (kind == 2 && i == 1)
          out[70] += 5 * hypot(w.d->qvel[0], w.d->qvel[1]);
        double start = now();
        auto y = x + 3 * w.N;
        if (kind == 1) {
          double theta = atan2(double(y[12]), double(y[11]));
          target = {cos(theta), sin(theta), tanh(2 * theta)};
        }
        Z z = instant(y);
        for (int j = 0; j < 3; j++)
          sum[j] += z[j];
        double var = l.b.tick(x,eps+50,a,false,false,sensory(target),0.,true);
        assert(var == 0);
        copy_n(a, w.N, u);
        *timing++ = (now() - start) * 1000;
        trace.tick(w,x,u);
        audit.observe(l.b,parent.b);
        assert(l.b.active==parent.b.active&&l.b.nov==parent.b.nov&&l.b.cooldown==parent.b.cooldown);
        assert(l.b.active==parent.b.active);
        bool cap;
        double step=w.step(u, l.mask, wind + 3 * sec, cap, l.torque) / 50;
        progress += step;
        if(kind==1)out[95+(sec>=30)]+=step*1000/30;
      }
      if (kind != 1) {
        auto p = out + (kind == 2 ? 49 : 0) + i * 7;
        Z z = finish(sum);
        for (int j = 0; j < 3; j++)
          p[j] += z[j] / 4;
        if (sec % 4 == 3) {
          Z mean{p[0], p[1], p[2]};
          double norm = sqrt(sq(mean));
          p[3] = norm ? (kind == 2 ? mean[0] * target[0]
                                   : mean[i / 2] * target[i / 2]) /
                            norm
                      : 0;
          p[4] = sqrt(sq(mean, target));
          p[5] = w.sublow > 0;
          p[6] = p[5] && p[4] <= .45;
        }
      }
    }
    same(l.b, parent.b);
    assert(!memcmp(l.b.self_rms,parent.b.self_rms,sizeof(l.b.self_rms)));
    assert(!memcmp(l.b.other_rms,parent.b.other_rms,sizeof(l.b.other_rms)));
    for(int i=0;i<w.N;i++)assert(l.b.a[i].out_ema==parent.b.a[i].out_ema);
    assert(!memcmp(l.b.center, parent.b.center, sizeof(l.b.center)));
    assert(!memcmp(l.b.beta, parent.b.beta, sizeof(l.b.beta)));
    assert(!memcmp(l.b.self,parent.b.self,sizeof(l.b.self))&&!memcmp(l.b.imu,parent.b.imu,sizeof(l.b.imu)));
    assert(l.b.baseline==parent.b.baseline&&l.b.smooth==parent.b.smooth);
    for(int i=0;i<w.N;i++)assert(!memcmp(&l.b.a[i].velocity,&parent.b.a[i].velocity,sizeof(Sensor)));
    trace.finish(sha+32*kind);
    complete(l, count, kind == 1 ? 30 : count);
    if (kind == 1) {
      out[42] = progress * 1000 / 60;
      out[43] = w.spawned - 1;
      out[44] = w.sublow > 0;
      out[45] = out[44] && out[42] >= 40;
    }
    out[46 + kind] = w.checks;
    out[82+4*kind]=audit.lo; out[83+4*kind]=audit.peaklo;
    out[84+4*kind]=audit.dual; out[85+4*kind]=audit.silent;
  }
}

Z rawz(const float *p){return {p[0],p[1],p[2]};}
Z normz(const float *p){return {p[0]/.20,p[1]/.20,p[2]/.80};}
void imitation(const Life &parent,const double *noise,const double *wind,
               const float *lib,bool wrong,double scale,double *probe,double *timing,
               unsigned char *sha, float *series) {
  Life l=parent;
  World &w=l.w;
  Trace trace;
  Audit audit;
  for(int s=0;s<80;s++){
    if(s==40)l.injury(300);
    w.sublow=1;
    Z sum{};
    for(int t=0;t<50;t++,noise+=62){
      int i=50*s+t, observed=wrong?((i/500+4)%8)*500+499-i%500:i;
      auto st=rawz(lib+observed*3);for(auto &x:st)x*=scale;
      F x[50],u[12];double a[12];
      w.obs(x,noise);
      auto y=x+3*w.N;
      Z z=instant(y);
      for(int j=0;j<3;j++){
        sum[j]+=z[j];
        if(series)series[3*i+j]=y[j==2?6:7+j];
      }
      double start=now();
      double var=l.b.tick(x,noise+50,a,false,false,st,0.,true);
      copy_n(a,w.N,u);
      *timing++=(now()-start)*1000;
      assert(var==0);
      trace.tick(w,x,u);
      audit.observe(l.b,parent.b);
        assert(l.b.active==parent.b.active&&l.b.nov==parent.b.nov&&l.b.cooldown==parent.b.cooldown);
      bool cap;
      w.step(u,l.mask,wind+3*s,cap,l.torque);
    }
    auto z=finish(sum);
    copy_n(z.begin(),3,probe+98+4*s);
    probe[101+4*s]=w.sublow>0;
  }
  same(l.b,parent.b);
  assert(!memcmp(l.b.self_rms,parent.b.self_rms,sizeof(l.b.self_rms)));
  assert(!memcmp(l.b.other_rms,parent.b.other_rms,sizeof(l.b.other_rms)));
  assert(!memcmp(l.b.center,parent.b.center,sizeof(l.b.center)));
  assert(!memcmp(l.b.beta,parent.b.beta,sizeof(l.b.beta)));
  assert(!memcmp(l.b.self,parent.b.self,sizeof(l.b.self))&&!memcmp(l.b.imu,parent.b.imu,sizeof(l.b.imu)));
  assert(l.b.baseline==parent.b.baseline&&l.b.smooth==parent.b.smooth);
  for(int i=0;i<w.N;i++){
    assert(!memcmp(&l.b.a[i].velocity,&parent.b.a[i].velocity,sizeof(Sensor)));
    assert(l.b.a[i].out_ema==parent.b.a[i].out_ema);
  }
  complete(l,80,40);
  probe[97]=w.checks;
  trace.finish(sha);
}
void runlife(int arm, int field, const float *dna, bool exam, int intervention,
             const double *noise, const double *wind, const double *intents,
             const double *goals, double *out, Record *log, double *probe,
             double *timing,unsigned char *sha,const float *target,const float *placebo,
             const float *lib,float *series) {
  Trace trace;
  const bool calm = !exam;
  bool freeze=intervention==1;
  double scale=intervention==4?2.:1.;
  assert(intervention>=0 && intervention<=6 && (exam||!intervention));

  Life l(model(field),dna,arm,field,intervention==5?8:(intervention==6?32:16));
  bool wrong=intervention==2;
  auto &w = l.w;
  auto &a = l.atlas;
  auto &b = l.b;
  Brain snap = b, before=b;
  double ms=0,mo=0,rho_rel=0;
  double rho_cmd = 0, known = 0;
  int upright = 0;
  for (int sec = 0; sec < 330; sec++) {
    if (sec == 0 || sec == 60 || sec == 300)
      l.injury(sec, calm);
    if (freeze && sec == 60)
      snap = b;
    w.sublow = 1;
    Z sum{}, cmd{};
    double var = 0;
    Record diag{}; diag.min_sigma=1;
    Audit audit;
    for (int t = 0; t < 50; t++, noise += 62) {
      F x[50], u[12];
      double act[12];
      w.obs(x, noise);
      before=b;
      double start = now();
      Z z = instant(x + 3 * w.N);
      for (int j = 0; j < 3; j++)
        sum[j] += z[j];
      bool learn=!(freeze && sec>=60);
      int off=3*(50*sec+t);
      Z st=rawz((wrong?placebo:target)+off);for(auto &x:st)x*=scale;
      {
        Z true_z=normz(target+off);
        for(int j=0;j<3;j++)cmd[j]+=scale*true_z[j];
      }
      bool obs=true;
      double current_var=b.tick(x,noise+50,act,true,learn,st,0.,obs);
      var+=current_var;
      copy_n(act, w.N, u);
      timing[sec * 50 + t] = (now() - start) * 1000;
      trace.tick(w,x,u);
      audit.observe(b,before);
      if(!learn)same(b,snap);
      {
        double ee=0;
        for(int j=0;j<3;j++){
          double s=x[3*w.N+(j<2?7+j:6)];
          double e=b.g.rel_match ? symlog(st[j]/b.other_rms[j].scale())-symlog(s/b.self_rms[j].scale())
                                 : symlog((st[j]-s)/b.self[j].scale());
          ee+=e*e;
        }
        diag.E+=b.E;
        diag.absV+=abs(b.Vprev);
        diag.absMod+=abs(b.mod);
        if(!obs){
          assert(!b.E && b.baseline==before.baseline && b.smooth==before.smooth);
          assert(abs(b.delta-b.g.gamma*(b.Vprev-before.Vprev))<1e-15);
          diag.blindTD+=abs(b.delta);diag.blindMod+=abs(b.mod);
        }
        diag.Vt+=b.Vprev;
        diag.abs_td+=abs(b.delta);
        diag.atp+=b.atp;
        diag.col+=b.col;
        diag.remodel+=b.remodel;diag.remodel_total+=b.remodel_total;
        diag.dither+=b.dither;
        assert(b.E==(obs?sqrt(ee/3):0.));
        double nv=0;
        for(int k=0;k<b.active;k++){nv+=b.value[k]*b.value[k];diag.beta+=b.beta[k]/b.active;}
        diag.norm_V+=sqrt(nv);
      }
      double rmean=0, s2=0;
      for(const auto &ch:b.a)rmean+=ch.r;
      rmean/=w.N;
      for(int j=0;j<w.N;j++){
        const auto &ch=b.a[j];
        const auto genes=b.g.b;
        double gate38=gate(genes[38]+genes[39]*ch.r+genes[40]*rmean);
        double sigma=.215*gate38;
        diag.action2+=act[j]*act[j];
        double post=act[j]-before.a[j].out_ema;
        assert(ch.out_ema==before.a[j].out_ema+b.g.rate*post);
        if(learn)for(int k=0;k<2*b.cap+9;k++){
          auto &prev=before.a[j].syn[k];
          assert(ch.syn[k].e==b.g.trace*prev.e+prev.lag);
          assert(ch.syn[k].lag==(k==2*b.cap+8?ch.dq:b.feat[k])*(sigma*ch.color));
        }
        diag.post+=abs(post);
        diag.xi+=abs(sigma*ch.color);
        diag.sigma+=sigma;
        diag.below+=sigma<.012;
        diag.above+=sigma>.203;
        diag.min_sigma=min(diag.min_sigma,sigma);
        diag.max_sigma=max(diag.max_sigma,sigma);
        s2+=sigma*sigma;
        double weight=b.a[j].syn[2*b.cap+8].w;
        diag.dq_mean+=weight;
        diag.dq_abs+=abs(weight);
        diag.dq_sq+=weight*weight;
        diag.dq_end[j]=weight;
      }
      assert(abs(s2/w.N-current_var)<1e-14);
      bool cap;
      w.step(u, l.mask, wind + 3 * sec, cap, l.torque);
    }
    if (freeze && sec >= 60)
      same(b, snap);
    cmd=finish(cmd);
    Z z = finish(sum);
    bool up = w.sublow > 0;
    upright += up;
    a.update(z, up);
    rho_cmd = .9 * rho_cmd + .1 * (up ? exp(-sq(z, cmd) / .245) : 0.);
    assert(rho_cmd >= 0 && rho_cmd <= 1);
    if(sec==0){ms=sq(z);mo=sq(cmd);}
    ms+=.05*(sq(z)-ms); mo+=.05*(sq(cmd)-mo);
    Z zs=z,zo=cmd;
    for(auto &x:zs)x/=sqrt(ms)+.15;
    for(auto &x:zo)x/=sqrt(mo)+.15;
    rho_rel=.9*rho_rel+.1*(up?exp(-sq(zs,zo)/.35):0.);
    assert(rho_rel>=0 && rho_rel<=1);
    double rho = rho_rel;
    if (sec >= 165)
      known += rho * a.V;
    log[sec] = {{z[0], z[1], z[2]},
                double(up),
                rho,
                a.V,
                double(a.size),
                var / 50,
                audit.sum/50,
                audit.peak/50,
                1.,
                {cmd[0], cmd[1], cmd[2]},
                rho_cmd,audit.lo,audit.peaklo,
                diag.E/50,diag.Vt/50,diag.atp/50,diag.abs_td/50,diag.col/50,
                diag.remodel/50,diag.norm_V/50,diag.dither/50,diag.beta/50,
                diag.dq_mean/(50*w.N),diag.dq_abs/(50*w.N),diag.dq_sq/(50*w.N)};
    copy_n(diag.dq_end,12,log[sec].dq_end);
    auto &r=log[sec];
    double count=50*w.N;
    r.post=diag.post/count; r.xi=diag.xi/count;
    r.sigma=diag.sigma/count; r.below=diag.below/count; r.above=diag.above/count;
    r.min_sigma=diag.min_sigma; r.max_sigma=diag.max_sigma;
    r.absV=diag.absV/50; r.blindTD=diag.blindTD/50; r.absMod=diag.absMod/50;
    r.blindMod=diag.blindMod/50; r.action2=diag.action2/count; r.active=b.active;r.remodel_total=diag.remodel_total/50;
    out[4]+=diag.atp/16500;
    probe[94]+=audit.silent;
    if(exam){
      constexpr int times[]={1,20,40,60,70,270,300,330};
      for(int j=0;j<8;j++) if(sec+1==times[j]) probe[72+j]=b.active;
      probe[71]=b.cap; probe[81]=b.active;
    }
    if (exam && sec == 269){
      imitation(l,noise,wind+810,lib,wrong,scale,probe,timing+16500,sha+32,series);
      probes(l,noise,wind+810,goals,probe,timing+20500,sha+64);
    }
  }
  trace.finish(sha);
  complete(l, 330, calm ? 0 : 240);
  out[0] = upright / 330. + (upright == 330);
  out[1] = known / 165;
  out[2] = l.torque;
  out[3] = w.checks;
}
