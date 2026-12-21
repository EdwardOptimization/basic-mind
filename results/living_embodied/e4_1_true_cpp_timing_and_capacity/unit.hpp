extern "C" int invariants(){
  using namespace quad;
  std::mt19937 rng(410151);
  std::uniform_real_distribution<float> draw(-3,3);
  for(int i=0;i<100000;i++){
    F g[P],b[8],flip[8];for(auto &u:g)u=draw(rng);
    Frame a;a.pre[0][0]=draw(rng);a.q[0]=draw(rng);a.dq[0]=draw(rng);
    a.mu=draw(rng);a.S=draw(rng);a.sigma=abs(draw(rng));a.r[0]=abs(draw(rng));
    F v=draw(rng),credit=draw(rng),m=abs(draw(rng));
    a.context(b,v,0,0);a.pre[0][0]*=-1;a.q[0]*=-1;a.dq[0]*=-1;a.context(flip,v,0,0);
    if(memcmp(b,flip,sizeof(b)))return 1;
    Cell c{draw(rng),draw(rng),draw(rng)};
    for(int k=0;k<4;k++){
      Cell x=delta(c,credit,m,g,k,b),y=delta({-c.w,-c.s,-c.t},-credit,m,g,k,b);
      if(x.w!=-y.w||x.s!=-y.s||x.t!=-y.t)return 2;
      for(auto z:{delta({},0,m,g,k,b),delta(c,credit,0,g,k,b)})
        if(z.w||z.s||z.t)return 3;
    }
    std::fill(g+80,g+144,0.f);
    Cell p=delta(c,credit,m,g,1,b),q=delta(c,credit,m,g,2,b);
    if(memcmp(&p,&q,sizeof(p)))return 4;
    std::fill(g+68,g+80,0.f);Cell y=delta(c,credit,m,g,0,b),z=delta(c,credit,m,g,2,b);
    if(memcmp(&y,&z,sizeof(y)))return 5;
  }
  double dna[144]{};dna[20]=.25;
  Brain a(dna);a.delayed=true;a.gate=1;a.pre[0][0]=1;a.ou[0][0]=2;a.ou[0][1]=8;
  float obs[D]{};
  if(a.update(1,obs,false,true)||a.elig[0][0])return 6;
  a.gate=0;a.ou[0][0]=-2;
  if(!a.update(1,obs,false,true)||a.elig[0][0]!=.5f||a.elig[0][1])return 7;
  if(a.update(1,obs,false,true)||a.elig[0][0]!=.5f)return 8;
  return 0;
}
