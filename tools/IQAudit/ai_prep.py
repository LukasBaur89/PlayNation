import subprocess, json
from pathlib import Path
import numpy as np
FF='/usr/bin/ffmpeg'
OUT=Path('/mnt/d/a64data/iq_ai'); OUT.mkdir(parents=True,exist_ok=True)
CLIPS={
 'bonfire': ('/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_Bonfire.mp4', 2.0, 30),
 'daylight1': ('/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_Daylight1.mp4', 2.0, 30),
 'chasing4': ('/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_Chasing4.mp4', 2.0, 30),
 'furniture': ('/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_Furniture.mp4', 2.0, 30),
}
N=16; F=1920*1080*3
def run(cmd):
    r=subprocess.run(cmd,capture_output=True)
    if r.returncode!=0: raise RuntimeError(r.stderr.decode('utf-8','replace')[-800:])
for name,(src,ss,fps) in CLIPS.items():
    d=OUT/name; d.mkdir(exist_ok=True)
    if (d/'srcY.npy').exists() and (d/'decY.npy').exists():
        print(name,'exists',flush=True); continue
    srcyuv=d/'src.yuv'
    run([FF,'-y','-v','error','-ss',str(ss),'-i',src,'-vf',f'fps={fps},scale=1920:1080:flags=lanczos,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=limited','-frames:v',str(N),'-f','rawvideo','-pix_fmt','yuv420p10le',str(srcyuv)])
    hevc=d/'stream.hevc'; target=int(12900000*N/fps/8)
    def enc(crf):
        run([FF,'-y','-v','error','-f','rawvideo','-pix_fmt','yuv420p10le','-s','1920x1080','-r',str(fps),'-color_primaries','bt2020','-color_trc','smpte2084','-colorspace','bt2020nc','-color_range','tv','-i',str(srcyuv),'-frames:v',str(N),'-c:v','libx265','-preset','medium','-crf','%.2f'%crf,'-x265-params','keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error','-pix_fmt','yuv420p10le',str(hevc)])
        return hevc.stat().st_size
    lo,hi=10.0,38.0; best=None
    for it in range(5):
        mid=round((lo+hi)/2,2); sz=enc(mid)
        if best is None or abs(sz-target)<abs(best[1]-target): best=(mid,sz)
        if sz>target: lo=mid
        else: hi=mid
    sz=enc(best[0]); dec=d/'dec.yuv'
    run([FF,'-y','-v','error','-i',str(hevc),'-frames:v',str(N),'-f','rawvideo','-pix_fmt','yuv420p10le',str(dec)])
    fs=open(srcyuv,'rb'); fd=open(dec,'rb'); sy=[]; dy=[]
    for i in range(N):
        bs=fs.read(F); bd=fd.read(F)
        sy.append(np.frombuffer(bs,dtype='<u2',count=1920*1080).reshape(1080,1920).copy())
        dy.append(np.frombuffer(bd,dtype='<u2',count=1920*1080).reshape(1080,1920).copy())
    np.save(d/'srcY.npy',np.stack(sy)); np.save(d/'decY.npy',np.stack(dy))
    srcyuv.unlink(); dec.unlink()
    meta={'name':name,'src':src,'fps':fps,'frames':N,'crf':best[0],'bytes':sz,'kbps':round(sz*8*fps/N/1000,1),'target_bytes':target}
    (d/'meta.json').write_text(json.dumps(meta,indent=1))
    print(name,'crf',best[0],'kbps',meta['kbps'],flush=True)
print('AI_PREP_DONE')
