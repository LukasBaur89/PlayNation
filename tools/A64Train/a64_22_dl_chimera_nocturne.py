import urllib.request, urllib.parse, hashlib, sys, time
from pathlib import Path
BASE = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
DEST = Path(r'F:\a64data\raw\new_sources'); DEST.mkdir(parents=True, exist_ok=True)
jobs = []
for i in range(6000, 6012):
    fn = 'Chimera_DCI4k5994p_HDR_P3PQ_%06d.tif' % i
    jobs.append(('netflix_chimera_tiff/' + fn, 'Chimera/tif_DCI4k5994p/' + fn))
for i in range(6000, 6012):
    fn = 'nocturne_120fps_s01e04_vdm_hdr_p3d65_pq_20180307_02_3840x2160_dovi_4000nit_%07d.exr' % i
    jobs.append(('netflix_nocturne_exr/' + fn, 'Nocturne/nocturne_120fps/s01e04/vdm/hdr/p3d65_pq/20180307_02/3840x2160/' + fn))
for rel, key in jobs:
    out = DEST / rel; out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        print('exists', rel.split('/')[-1], out.stat().st_size, flush=True); continue
    url = BASE + urllib.parse.quote(key)
    h = hashlib.sha256(); n = 0
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'curl/8'})
            with urllib.request.urlopen(req, timeout=180) as r, open(out, 'wb') as f:
                while True:
                    b = r.read(1024 * 1024)
                    if not b: break
                    f.write(b); h.update(b); n += len(b)
            break
        except Exception as e:
            print('retry', rel.split('/')[-1], attempt + 1, type(e).__name__, str(e)[:80], flush=True); time.sleep(3)
            try: out.unlink()
            except Exception: pass
    else:
        print('FAILED', rel, flush=True); sys.exit(1)
    print('downloaded', rel.split('/')[-1], n, 'sha256', h.hexdigest()[:16], flush=True)
print('CHIMERA_NOCTURNE_DONE')
