import urllib.request, urllib.parse, hashlib, sys, time
from pathlib import Path
BASE = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
DEST = Path(r'F:\a64data\raw\new_sources\netflix_cosmos_exr'); DEST.mkdir(parents=True, exist_ok=True)
for i in range(6000, 6012):
    fn = 'CosmosLaundromat_2k24p_HDR_P3PQ_%05d.exr' % i
    out = DEST / fn
    if out.exists() and out.stat().st_size > 0:
        print('exists', fn, out.stat().st_size, flush=True); continue
    url = BASE + urllib.parse.quote('CosmosLaundromat/exr/' + fn)
    h = hashlib.sha256(); n = 0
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
            print('retry', fn, attempt + 1, type(e).__name__, flush=True); time.sleep(3)
    else:
        print('FAILED', fn, flush=True); sys.exit(1)
    print('downloaded', fn, n, 'sha256', h.hexdigest()[:16], flush=True)
print('COSMOS_EXR_DONE')
