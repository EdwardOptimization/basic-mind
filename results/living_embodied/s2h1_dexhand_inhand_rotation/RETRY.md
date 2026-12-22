# 数值求解重试

初次训练在第 3 代 Hand16 出现 512。依据本机 mujoco_warp/_src/types.py 的 OverflowType.ITERATIONS 和 solver.py 的停止逻辑，仅将训练 Newton 迭代上限从 8 提至 32。收敛准则、容量、DNA、种子、评分、零溢出要求不变。原预检零迭代越界，复查原锁后从头重跑，前两代同时作逐位回归。原生 cone=1 和 XML 保持原样。初次尝试保守预留 180 秒，重试外层 timeout 4920 秒；正式采用完整重跑。
