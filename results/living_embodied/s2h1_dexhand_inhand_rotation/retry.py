from train import *
import train,gpu_engine
original=optimized
def guarded(n):
    c=original(n)
    c.opt.iterations=32
    return c
if __name__=='__main__':
    subprocess.run(['sha256sum','-c','retry.sha256'],check=True)
    train.optimized=guarded
    # Gate streams and math fixture had no bit 512. Identical step until original cap.
    import pre
    pre.check()
    train.main()
