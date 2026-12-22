import struct, urllib.request, hashlib, time, sys
from pathlib import Path
BASE = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
KEY = 'SolLevante/hdr10/SolLevante_HDR10_r2020_ST2084_UHD_24fps_1000nit.mov'
DEST = Path(r'F:\a64data\raw\new_sources\netflix_sollevante_prores'); DEST.mkdir(parents=True, exist_ok=True)
moov = Path(r'E:\pxplay\work\out\a64\sollevante_moov.bin').read_bytes()
def boxes(buf, off, end):
    res = []; p = off
    while p + 8 <= end:
        sz, typ = struct.unpack('>I4s', buf[p:p + 8]); hdr = 8
        if sz == 1: sz = struct.unpack('>Q', buf[p + 8:p + 16])[0]; hdr = 16
        if sz < hdr or p + sz > end: break
        res.append((typ.decode('latin1'), p, hdr, sz)); p += sz
    return res
def child(buf, box, name):
    for t, p, h, sz in boxes(buf, box[1] + box[2], box[1] + box[3]):
        if t == name: return (t, p, h, sz)
top = boxes(moov, 8, len(moov))
trak = [b for b in top if b[0] == 'trak'][0]
stbl = child(moov, child(moov, child(moov, trak, 'mdia'), 'minf'), 'stbl')
stsz = child(moov, stbl, 'stsz'); ssz, cnt = struct.unpack('>II', moov[stsz[1] + 12:stsz[1] + 20]); assert ssz == 0
sizes = list(struct.unpack('>%dI' % cnt, moov[stsz[1] + 20:stsz[1] + 20 + 4 * cnt]))
co64 = child(moov, stbl, 'co64'); n = struct.unpack('>I', moov[co64[1] + 12:co64[1] + 16])[0]; assert n == cnt
offs = list(struct.unpack('>%dQ' % n, moov[co64[1] + 16:co64[1] + 16 + 8 * n]))
frames = list(range(6000, 6012)); meta = {'file': KEY, 'frames': frames, 'codec': 'ap4x', 'width': 3840, 'height': 2160, 'fps': 24, 'samples': []}
for idx in frames:
    out = DEST / ('sol_%05d.ap4x' % idx); a = offs[idx]; b = a + sizes[idx] - 1
    if out.exists() and out.stat().st_size == sizes[idx]:
        print('exists', out.name, out.stat().st_size, flush=True); meta['samples'].append({'idx': idx, 'offset': a, 'size': sizes[idx], 'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}); continue
    for attempt in range(4):
        try:
            req = urllib.request.Request(BASE + urllib.request.quote(KEY), headers={'Range': 'bytes=%d-%d' % (a, b), 'User-Agent': 'curl/8'})
            with urllib.request.urlopen(req, timeout=300) as r: d = r.read()
            assert len(d) == sizes[idx]; out.write_bytes(d); break
        except Exception as e:
            print('retry', idx, attempt + 1, type(e).__name__, flush=True); time.sleep(3)
    else:
        print('FAILED', idx, flush=True); sys.exit(1)
    h = hashlib.sha256(d).hexdigest(); meta['samples'].append({'idx': idx, 'offset': a, 'size': sizes[idx], 'sha256': h})
    print('downloaded', out.name, len(d), h[:16], flush=True)
import json
Path(r'E:\pxplay\work\out\a64\a64_22_sollevante_samples.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
print('SOL_SAMPLES_DONE')
