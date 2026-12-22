from tables import *
def section():
    print('## 训练与选冠\n')
    print('左四列为每臂两重复的群体平均适应度，后四列合并四臂。在每条生命内先算轴均值再取几何分。\n')
    training()
    print()
    sel=js('selection')
    ori=np.load('raw/evolution.npz')['origin']
    table([['臂','重复 0 · 80 / 100 / 120 / 最佳个体','重复 1 · 80 / 100 / 120 / 最佳个体','获选重复 / 来源','健康分']]+[[a,*[' / '.join(map(fmt,x[j:j+4])) for j in [0,4]],str(k//4)+' / '+([f'第 {n} 代均值' for n in [80,100,120]]+[f'第 {ori[i,k//4,0]} 代个体 {ori[i,k//4,1]}'])[k%4],fmt(x[k])] for i,(a,x,k) in enumerate(zip(A,sel['scores'],sel['selected']))])
    print('\n## 终点克隆纯读\n')
    print('每个分组依次给出 K、cos 和严格通过率。主轴 K₃ 按每个种子、每只手的六个主轴计算，再跨手和种子取均值。14 态 K 包含全部对角，保留负值。\n')
    summary()
    print()
    table([['臂','初学 K','快访 K','纯读 K','纯读 cos','严格通过数 / 1344','纯读 U']]+[[a,*[fmt(v(a,'All',k)) for k in ['K_first','K_fast','K_read_signed','cos_read']],int(v(a,'All','n_pass')),pct(v(a,'All','U_read'))] for a in A])
    print('\n### 各方向的独立结果\n')
    targets=np.load('raw/blind_input.npz')['targets']
    table([['单位目标方向的符号','A · K / cos / 通过率','B','C','D']]+[[' '.join('+' if x>0 else '−' if x<0 else '0' for x in z),*[' / '.join([fmt(v(a,'Axis'+str(i))),fmt(v(a,'Axis'+str(i),'cos_read')),pct(v(a,'Axis'+str(i),'pass_read'))]) for a in A]] for i,z in enumerate(targets)])
    print('\n## 零重训迁移\n')
    table([['臂','质量','Hand16 K','Hand20 K','Hand24 K','三手 K','三手 K₃','三手严格率','Hand24 严格率']]+[[a,wt,*[fmt(v(a+s,h)) for h in ['Hand16','Hand20','Hand24','All']],fmt(v(a+s,'All','K3')),pct(v(a+s,'All','pass_read')),pct(v(a+s,'Hand24','pass_read'))] for a in A for wt,s in [('60 g',''),('90 g','-90g')]])
    print('\n## 扩容与干预\n')
    print('下表均为 14 态纯读 K，M 为允许的容量。Flat 无主干，M=0 不适用。\n')
    table([['臂','M=0','4','8','16','32','NoPlastic','WrongTarget','DoubleScale']]+[[a,*[fmt(v(a+s)) if s!='0' or a in 'CD' else '—' for s in ['0','4','8','','32','-NoPlastic','-WrongTarget','-DoubleScale']]] for a in A])
    print('\n断肌腱测试从初学终点分支，同噪声快访，按前后各七段计算相对健全分支的差。恢复量为后半差减前半差。接回后的差以额外一轮健康快访为对照。\n')
    table([['臂','断裂期 K','前半差','后半差','恢复量','接回 K','接回差']]+[[a,*[fmt(v(a,'All',k)) for k in ['K_cut','cut_early_gap','cut_late_gap','recovery','K_repaired','repair_gap']]] for a in A])
    print('\n## 配对检验\n')
    print(f'将同一种子的各手、目标先汇总，以 32 个配对差做双侧精确 Wilcoxon 符号秩检验。剔除零差，并列用平均秩，整数动态规划枚举符号分布。全局对 {len(P)} 项一起作 Holm 校正，{sum(int(x["reject"]) for x in P.values())} 项在 0.05 水平通过。完整清单见 results/paired_holm.csv。下表报告均差与校正 p。\n')
    def cells(scope,metric,contrast):
        row=P[scope,metric,contrast]
        return fmt(float(row['mean_delta']))+' / '+format(float(row['p_holm']),'.3g')
    table([['对比','14 态 K','主轴 K₃','X 通过率','Y 通过率']]+[[c,*[cells(s,k,c) for s,k in [('All','K_read_signed'),('All','K3'),('X','pass_read'),('Y','pass_read')]]] for c in ['TactileLoad','TrunkRes','Interaction','B-A','D-C','D-A']])
    print()
    table([['臂','Hand24 减两训练手','90 g 减 60 g','M32 减 16','NoPlastic 减正常','反向减正常','双倍减正常']]+[[a,cells('Hand24','K_read_signed',a+' H24 minus train'),*[cells('All','K_read_signed',t) for t in [a+'-90g minus '+a,a+' M32-M16',a+'-NoPlastic minus '+a,a+'-WrongTarget minus '+a,a+'-DoubleScale minus '+a]]] for a in A])
if __name__=='__main__':section()
