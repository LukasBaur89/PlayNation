import urllib.request, urllib.parse, sys, time
from pathlib import Path
BASE = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
DEST = Path(r'D:\a64tmp\raw23')
PLANS = {
 'netflix_sparks': ('sparks/HDR10_1000nit_PQ_2020_image_sequence/SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif', [6000, 7500, 4500, 9000, 10500], 1, 0),
 'netflix_meridian': ('Meridian/tiffs/Meridian_UHD4k5994p_HDR_P3PQ_%05d.tif', [11988, 719, 7193, 17982, 24456], 1, 0),
 'netflix_chimera': ('Chimera/tif_DCI4k2398p/Chimera_DCI4k2398p_HDR_P3PQ_%05d.tif', [500, 1582, 4316, 6402, 8200], 1, 0),
 'netflix_nocturne': ('Nocturne/nocturne_120fps/s01e04/vdm/hdr/p3d65_pq/20180307_02/3840x2160/nocturne_120fps_s01e04_vdm_hdr_p3d65_pq_20180307_02_3840x2160_dovi_4000nit_%07d.exr', [4000, 6500, 9000, 22000, 26000], 4, 0),
}
gname = sys.argv[1]
keypat, wins, stride, skip = PLANS[gname]
d = DEST / gname; d.mkdir(parents=True, exist_ok=True)
frames = sorted(set(w + stride * k for w in wins[1:] for k in range(12)))
print('group', gname, 'new frames', len(frames), frames[:3], frames[-3:], flush=True)
t0 = time.time(); nok = 0
for i in frames:
    fn = ('%07d.exr' if keypat.endswith('.exr') else '%05d.tif') % i
    out = d / fn
    if out.exists() and out.stat().st_size > 0: nok += 1; continue
    url = BASE + urllib.parse.quote(keypat % i)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'curl/8'})
            with urllib.request.urlopen(req, timeout=180) as r, open(out, 'wb') as f:
                while True:
                    b = r.read(1024 * 1024)
                    if not b: break
                    f.write(b)
            nok += 1; break
        except Exception as e:
            print('retry', fn, attempt + 1, type(e).__name__, str(e)[:80], flush=True); time.sleep(3)
            try: out.unlink()
            except Exception: pass
    else:
        print('FAILED', fn, flush=True); sys.exit(1)
    if nok % 8 == 0: print('downloaded', nok, '/', len(frames), '%.0fs' % (time.time() - t0), flush=True)
print('DL_NETFLIX23_DONE', gname, nok, len(frames), '%.0fs' % (time.time() - t0), flush=True)
