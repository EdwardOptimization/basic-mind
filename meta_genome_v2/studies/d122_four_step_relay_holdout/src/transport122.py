"""Bitwise receipts and optional compact archives. Bodies cannot see this module."""
from stage122 import *
import os
def receipt(target,name,program,tape,flags):
    # Only the local machine retains the compressed complete tape.
    import zstandard as zstd
    encoded=np.ascontiguousarray(tape.view(np.uint8).reshape(-1,16).T)
    compressor=zstd.ZstdCompressor(level=3,threads=min(4,int(os.getenv('OMP_NUM_THREADS','1'))),write_checksum=True)
    raw=compressor.compress(encoded)
    decoded=zstd.ZstdDecompressor().decompress(raw)
    checked=np.frombuffer(decoded,np.uint8).reshape(16,-1).T.copy().view('<u4').reshape(tape.shape)
    same(tape,checked,'compression')
    path=target/(name+'.zst')
    with path.open('xb') as f:f.write(raw)
    packet(target/(name+'.receipt.npz'),root=program,instant=flags,sha256=fingerprint(np.frombuffer(raw,np.uint8)))
def recover(folder,name,shape):
    import zstandard as zstd
    with np.load(folder/(name+'.receipt.npz'),allow_pickle=False) as bank:
        root,flags,sig=bank['root'],bank['instant'],bank['sha256']
    raw=(folder/(name+'.zst')).read_bytes()
    eq(sig,fingerprint(np.frombuffer(raw,np.uint8)))
    x=zstd.ZstdDecompressor().decompress(raw)
    data=np.frombuffer(x,np.uint8).reshape(16,-1).T.copy().view('<u4').reshape((*shape,4))
    return data,root,flags
def blocknames(panel):
    for offset in range(0,NO,STEP):
        yield offset,f'{PANELS[panel]}_{offset:04}'

