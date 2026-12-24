import urllib.request, urllib.parse, hashlib, sys, time
from pathlib import Path
BASE = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
DEST = Path(r'F:\a64data\raw\new_sources'); DEST.mkdir(parents=True, exist_ok=True)
jobs = [
    ('netflix_meridian/Meridian_UHD4k5994_HDR_P3PQ.mp4', 'Meridian/Meridian_UHD4k5994_HDR_P3PQ.mp4'),
    ('netflix_cosmos/CosmosLaundromat_2k24p_HDR_P3PQ.mp4', 'CosmosLaundromat/CosmosLaundromat_2k24p_HDR_P3PQ.mp4'),
]
for i in range(6000, 6012):
    fn = 'SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif' % i
    jobs.append(('netflix_sparks/hdr10_tiff/' + fn, 'sparks/HDR10_1000nit_PQ_2020_image_sequence/' + fn))
for rel, key in jobs:
    out = DEST / rel; out.parent.mkdir(parents=True, exist_ok=True)
    url = BASE + urllib.parse.quote(key)
    if out.exists() and out.stat().st_size > 0:
        print('exists', rel, out.stat().st_size, flush=True); continue
    t0 = time.time(); h = hashlib.sha256(); n = 0
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'curl/8'})
            with urllib.request.urlopen(req, timeout=120) as r, open(out, 'wb') as f:
                while True:
                    b = r.read(1024 * 1024)
                    if not b: break
                    f.write(b); h.update(b); n += len(b)
            break
        except Exception as e:
            print('retry', rel, attempt + 1, type(e).__name__, e, flush=True); time.sleep(3)
    else:
        print('FAILED', rel, flush=True); sys.exit(1)
    print('downloaded', rel, n, 'bytes', '%.1fs' % (time.time() - t0), 'sha256', h.hexdigest()[:16], flush=True)
print('DL_DONE')
