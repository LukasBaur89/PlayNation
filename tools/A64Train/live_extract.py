import zipfile, sys, os, hashlib
from pathlib import Path
Z = r'D:\a64tmp\LIVE_HDR_MP4.zip'
DEST = Path(r'F:\a64data\raw\new_sources\live_hdr\refs'); DEST.mkdir(parents=True, exist_ok=True)
names = sys.argv[1:]
z = zipfile.ZipFile(Z)
allnames = {i.filename.split('/')[-1]: i for i in z.infolist() if i.filename.endswith('.mp4')}
for n in names:
    fn = n if n.endswith('.mp4') else n + '.mp4'
    if fn not in allnames: print('MISSING', fn); continue
    info = allnames[fn]; out = DEST / fn
    if out.exists() and out.stat().st_size == info.file_size: print('exists', fn, out.stat().st_size); continue
    with z.open(info) as src, open(out, 'wb') as dst:
        while True:
            b = src.read(8 * 1024 * 1024)
            if not b: break
            dst.write(b)
    h = hashlib.sha256()
    with open(out, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    print('extracted', fn, out.stat().st_size, h.hexdigest()[:16], flush=True)
print('LIVE_EXTRACT_DONE')
