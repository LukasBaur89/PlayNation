import subprocess, sys, os, numpy as np
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/A64Train')
import a648_pipeline as P
REF = '/mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_%s.mp4'
name = sys.argv[1]; fps = float(sys.argv[2]); starts = [int(x) for x in sys.argv[3].split(',')]
target = int(8960000 * 12 / fps / 8)
FF = '/usr/bin/ffmpeg'
def run(cmd, t=300):
    r = subprocess.run(cmd, capture_output=True, timeout=t)
    if r.returncode != 0: raise RuntimeError(r.stderr[-200:])
for s in starts:
    sel = "select='between(n\\,%d\\,%d)'" % (s, s + 11)
    vf = sel + ",scale=in_color_matrix=bt2020:in_range=tv:out_range=limited:out_color_matrix=bt2020:flags=lanczos,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=limited"
    run([FF, '-y', '-v', 'error', '-i', REF % name, '-vf', vf, '-vsync', '0', '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '/tmp/sw/src.yuv'])
    src = np.fromfile('/tmp/sw/src.yuv', dtype='<u2')
    # extract full-res reference low-res luma for motion estimate
    def enc(crf):
        r = subprocess.run([FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', str(fps), '-i', '/tmp/sw/src.yuv', '-frames:v', '12', '-c:v', 'libx265', '-preset', 'medium', '-crf', '%.2f' % crf, '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:log-level=error', '-pix_fmt', 'yuv420p10le', '/tmp/sw/out.hevc'], capture_output=True, timeout=300)
        return os.path.getsize('/tmp/sw/out.hevc')
    lo, hi = 8.0, 34.0; best = None
    for it in range(9):
        mid = round((lo + hi) / 2, 2); sz = enc(mid)
        if best is None or abs(sz - target) < abs(best[1] - target): best = (mid, sz)
        if sz > target: lo = mid
        else: hi = mid
    crf, sz = best; enc(crf)
    run([FF, '-y', '-v', 'error', '-i', '/tmp/sw/out.hevc', '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '/tmp/sw/dec.yuv'])
    dec = np.fromfile('/tmp/sw/dec.yuv', dtype='<u2').reshape(12, -1)
    uniq = []; means = []; stds = []; lrs = []
    for i in range(12):
        Yp, rgb = P.decode_stream_frame(dec[i])
        in4 = P.pixel_unshuffle2(Yp)
        uniq.append(int(np.unique(in4[0].astype(np.float16)).size))
        means.append(float(Yp.mean())); stds.append(float(Yp.std())); lrs.append(P.bilinear_resize(Yp, 384, 683))
    diffs = [float(np.abs(lrs[i] - lrs[i - 1]).mean()) for i in range(1, 12)]
    print('%-11s s=%4d crf=%.2f bytes=%d(%.2fM) uniq_min=%d uniq_all=%s mean=%.3f std=%.3f mindiff=%.4f' % (name, s, crf, sz, sz * 8 * fps / 12 / 1e6, min(uniq), uniq, np.mean(means), np.mean(stds), min(diffs)), flush=True)
