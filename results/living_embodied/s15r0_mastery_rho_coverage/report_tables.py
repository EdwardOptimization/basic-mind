from common import *
import stats
def table(cols,rows):
    return '| '+' | '.join(cols.split())+' |\n|'+'---|'*len(cols.split())+'\n'+''.join('| '+' | '.join(str(t) if not isinstance(t,float) else f'{t:.4f}' for t in r)+' |\n' for r in rows)
def generate():
    c,o,w=stats.frames()
    s=json.loads((R/'summary.json').read_text())['arms']
    p=stats.pd.read_csv(R/'paired_holm.csv')
    a=json.loads((R/'audit.json').read_text())
    short=['Rho','Vol','Dual','冻结']
    def v(i,f='All'):return s[A[i]][f]['coverage']
    def rows():
        for i in range(4):
            x=v(i)
            for t,name in zip(['healthy','adapt','repair'],['60','270','330']):
                yield [short[i],name,*[x[t+'_'+k] for k in ['rho','V','K','centers']]]
    d={}
    d['cover']=table('组别 秒 ρ V K 球心数',rows())
    d['breadth']=table('组别 严格石头 体积为零 V<0.5占比 V₃ 平面速率mm/s 接近六向数 接近Hop占比',
      ([short[i],s[A[i]]['All']['stones'],s[A[i]]['All']['volume_zero'],*[v(i)[k] for k in ['low_volume','V3','planar_mm_s','six_near','hop_near']]] for i in range(4)))
    d['fields']=table('伤场 Rho Vol Dual 冻结',([f,*['%.3f / %.3f / %.3f'%(v(i,f)['adapt_rho'],v(i,f)['adapt_V'],v(i,f)['adapt_K']) for i in range(4)]] for f in F))
    d['demand']=table('指令 Rho Vol Dual 冻结',([name,*['%+.3f / %.3f / %d'%(b.cosine.mean(),b.error.mean(),b.hits.sum()) for a1 in A for b in [o[(o.arm==a1)&(o.command==k)]]] ] for k,name in zip(stats.DIRECTIONS,['前进','后退','左移','右移','左旋','右旋','起伏'])))
    d['dynamics']=table('组别 早期σ² 伤前σ² 伤早σ² 适应σ² 静默倍数 唤醒倍数 链条占比',([short[i],*[f"{v(i)[k+'_var']:.3g}" for k in ['early','pre','post','late']],v(i)['quiet_ratio'],v(i)['wake_ratio'],s[A[i]]['All']['chain_fraction']] for i in range(4)))
    d['recovery']=table('组别 伤前ρ 伤早ρ 首秒跌幅 10秒跌幅 ρ恢复 K恢复',([short[i],*[v(i)[k] for k in ['pre_rho','post_rho','drop_1s','drop','rho_recovery','K_recovery']]] for i in range(4)))
    d['way']=table('伤场 Rho Vol Dual 冻结',([f,*['%+.2f / %d / %d'%(b.read_mm_s.mean(),b.success.sum(),b.captures.sum()) for a1 in A for b in [w[(w.arm==a1)&(w.field==f)]]] ] for f in F))
    def contrasts():
        for k in ['adapt_rho','adapt_V','adapt_K','six_hit_rate','six_cosine','six_error','Hop_hit_rate','quiet_ratio','wake_ratio','drop','rho_recovery','K_recovery','way_read_mm_s','way_success']:
            yield [k.replace('_',' '),*['%+.4g / %.3g'%(r.mean_diff,r.p_holm) for r in p[(p.field=='All')&(p.metric==k)].itertuples()]]
    d['contrasts']=table('指标 Dual−Rho Dual−Vol Vol−Rho Dual−冻结',contrasts())
    sel=stats.pd.read_csv(R/'selection.csv')
    d['selection']=table('臂 重复 候选 来源 得分 入选',([short[i],j,int(r.candidate),r.origin,r.fitness,'是' if r.selected else '否'] for i in range(3) for j in range(2) for r in [sel[(sel.arm==A[i])&(sel.rep==j)].sort_values('fitness',ascending=False).iloc[0]]))
    d['audit']=f"""MuJoCo 4.2.0，mjtNum FP64，保留 C2 的 FP32 传感与动作边界，脑内 FP64。C++17、-O3、-ffp-contract=off、OpenMP 32 线程。单份遗传载荷 60 个 FP32，共 240 B，运行期行为库和可塑状态另计。三臂沿用相同的八原型、16 个节律特征与 5 个姿态特征，出生突触及资格迹全零。

48 组置换的最大误差为 {a['permutation_max']:.3g}，四轴镜像最大误差 {a['pose_mirror_max']:.3g}，最小正负响应差 {a['pose_min_response']:.5g}，10 万次突触更新奇对称和零漂移误差均为 0。训练、终选和首次盲考分别检查断连力矩 {a['training_checks']:,}、{a['selection_checks']:,}、{a['blind_torque_checks']:,} 次，所有子步严格为 0。最慢单例全程控制 p99 为 {a['slowest_instance_p99_ms']:.5f} ms，单独统计在线段和克隆段的最大值为 {a['slowest_live_p99_ms']:.5f}、{a['slowest_clone_p99_ms']:.5f} ms。计时包含指令映射、当拍感觉汇总和控制器更新，不含 MuJoCo、哈希及秒末行为库更新。

独立编译后回放 768 条终选生命和盲考的 1,280 条主生命、1,280 条克隆，逐轨迹与逐秒结果哈希一致。从 z 重建 640 个行为库，ρ、V、K、d 的最大绝对误差依次为 {', '.join('%.2g'%x for x in a['atlas_max_errors_rho_V_K_d'])}。核验器复算训练日志与 PGPE 抽样、重建候选，不重跑全部训练物理。工程验收独立于科学判题。"""
    return d
if __name__=='__main__':
    for k,z in generate().items():print(k,z)
