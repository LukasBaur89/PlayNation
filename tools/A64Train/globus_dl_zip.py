import urllib.request, os, time, sys
from pathlib import Path
TOK = os.environ.get('GLOBUS_TOK', '')
URL = 'https://g-5cbacc.3d2bab.75bc.data.globus.org/LIVE_HDR_MP4.zip?download=1'
OUT = Path(r'D:\a64tmp\LIVE_HDR_MP4.zip'); OUT.parent.mkdir(parents=True, exist_ok=True)
assert TOK, 'no token'
total = 6283185307  # placeholder; will read from Content-Range
t0 = time.time()
for attempt in range(6):
    have = OUT.stat().st_size if OUT.exists() else 0
    hdrs = {'User-Agent': 'Mozilla/5.0', 'Authorization': 'Bearer ' + TOK}
    if have > 0: hdrs['Range'] = 'bytes=%d-' % have
    try:
        req = urllib.request.Request(URL, headers=hdrs)
        with urllib.request.urlopen(req, timeout=180) as r:
            cr = r.headers.get('Content-Range') or ''
            if '/' in cr:
                total = int(cr.split('/')[-1])
                if have == 0 and r.status == 206: pass
            elif r.headers.get('Content-Length'):
                total = int(r.headers['Content-Length'])
            print('status', r.status, 'have', have, 'total', total, 'remainingGB', round((total - have) / 1e9, 2), flush=True)
            mode = 'ab' if r.status == 206 else 'wb'
            n = have
            with open(OUT, mode) as f:
                while True:
                    b = r.read(8 * 1024 * 1024)
                    if not b: break
                    f.write(b); n += len(b)
                    if n % (256 * 1024 * 1024) < len(b):
                        el = time.time() - t0; print('progress %.2f GB / %.2f GB  %.1f MB/s' % (n / 1e9, total / 1e9, n / 1e6 / max(el, 0.1)), flush=True)
        if OUT.stat().st_size >= total: break
    except Exception as e:
        print('retry', attempt + 1, type(e).__name__, str(e)[:120], flush=True); time.sleep(5)
print('DONE size', OUT.stat().st_size, 'expected', total, 'in %.0fs' % (time.time() - t0), flush=True)
