import urllib.request, struct, sys, json
BASE = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
KEY = 'SolLevante/hdr10/SolLevante_HDR10_r2020_ST2084_UHD_24fps_1000nit.mov'
def rng(a, b):
    req = urllib.request.Request(BASE + urllib.request.quote(KEY), headers={'Range': 'bytes=%d-%d' % (a, b), 'User-Agent': 'curl/8'})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()
SIZE = 37392798951
tail = rng(SIZE - 4 * 1024 * 1024, SIZE - 1)
i = tail.rfind(b'moov'); start = i - 4
msize = struct.unpack('>I', tail[start:start + 4])[0]
moov = tail[start:start + msize]
open('E:/pxplay/work/out/a64/sollevante_moov.bin', 'wb').write(moov)

def boxes(buf, off=0, end=None, depth=0, out=None):
    if end is None: end = len(buf)
    res = []
    p = off
    while p + 8 <= end:
        sz, typ = struct.unpack('>I4s', buf[p:p + 8]); hdr = 8
        if sz == 1:
            sz = struct.unpack('>Q', buf[p + 8:p + 16])[0]; hdr = 16
        elif sz == 0:
            sz = end - p
        if sz < hdr or p + sz > end: break
        res.append((typ.decode('latin1'), p, hdr, sz))
        p += sz
    return res

def find_all(buf, off, end, path):
    # recursive by path list
    pass

def child(buf, box, name):
    for t, p, h, sz in boxes(buf, box[1] + box[2], box[1] + box[3]):
        if t == name: return (t, p, h, sz)
    return None

def parse_trak(buf, trak):
    r = {}
    mdia = child(buf, trak, 'mdia'); 
    if not mdia: return r
    hdlr = child(buf, mdia, 'hdlr')
    r['handler'] = buf[hdlr[1] + 8 + 8:hdlr[1] + 8 + 12].decode('latin1') if hdlr else None
    mdhd = child(buf, mdia, 'mdhd'); v = buf[mdhd[1] + 8]
    if v == 1: timescale, duration = struct.unpack('>IQ', buf[mdhd[1] + 8 + 20:mdhd[1] + 8 + 32])
    else: timescale, duration = struct.unpack('>II', buf[mdhd[1] + 8 + 12:mdhd[1] + 8 + 20])
    r['timescale'] = timescale; r['duration'] = duration; r['sec'] = duration / timescale
    minf = child(buf, mdia, 'minf'); stbl = child(buf, minf, 'stbl')
    if not stbl: return r
    stsd = child(buf, stbl, 'stsd'); n = struct.unpack('>I', buf[stsd[1] + 8 + 4:stsd[1] + 8 + 8])[0]
    e = stsd[1] + 16; esz, efmt = struct.unpack('>I4s', buf[e:e + 8]); r['codec'] = efmt.decode('latin1'); r['stsd_len'] = esz
    # depth & dimensions in visual sample entry
    w, h = struct.unpack('>HH', buf[e + 8 + 24:e + 8 + 28]); depth = struct.unpack('>H', buf[e + 8 + 50:e + 8 + 52])[0]
    r['width'] = w; r['height'] = h; r['depth'] = depth
    stts = child(buf, stbl, 'stts'); n = struct.unpack('>I', buf[stts[1] + 8 + 4:stts[1] + 8 + 8])[0]
    ents = [struct.unpack('>II', buf[stts[1] + 16 + 8 * k:stts[1] + 16 + 8 * k + 8]) for k in range(n)]
    r['stts_n'] = n; r['stts_first'] = ents[:3]; r['n_samples_ts'] = sum(c for c, _ in ents)
    stsz = child(buf, stbl, 'stsz'); ssz, cnt = struct.unpack('>II', buf[stsz[1] + 8 + 4:stsz[1] + 8 + 12]); r['n_samples'] = cnt; r['fixed_size'] = ssz
    if ssz == 0:
        sizes = list(struct.unpack('>%dI' % cnt, buf[stsz[1] + 8 + 12:stsz[1] + 8 + 12 + 4 * cnt]))
    else:
        sizes = [ssz] * cnt
    r['sizes_head'] = sizes[:3]; r['sizes_tail'] = sizes[-3:]
    stsc = child(buf, stbl, 'stsc'); n = struct.unpack('>I', buf[stsc[1] + 8 + 4:stsc[1] + 8 + 8])[0]
    stsc_e = [struct.unpack('>III', buf[stsc[1] + 16 + 12 * k:stsc[1] + 16 + 12 * k + 12]) for k in range(n)]
    r['stsc'] = stsc_e[:20]; r['stsc_n'] = n
    stco = child(buf, stbl, 'stco'); co64 = child(buf, stbl, 'co64')
    if stco:
        n = struct.unpack('>I', buf[stco[1] + 8 + 4:stco[1] + 8 + 8])[0]; offs = list(struct.unpack('>%dI' % n, buf[stco[1] + 8 + 8:stco[1] + 8 + 8 + 4 * n])); r['co64'] = False
    else:
        n = struct.unpack('>I', buf[co64[1] + 8 + 4:co64[1] + 8 + 8])[0]; offs = list(struct.unpack('>%dQ' % n, buf[co64[1] + 8 + 8:co64[1] + 8 + 8 + 8 * n])); r['co64'] = True
    r['n_chunks'] = n; r['chunk0'] = offs[0]; r['chunk_last'] = offs[-1]
    # sample offsets
    samp = []
    # expand stsc
    chunk_idx = 0
    for k, (first_chunk, spc, sdi) in enumerate(stsc_e):
        last_chunk = (stsc_e[k + 1][0] - 1) if k + 1 < len(stsc_e) else n
        for c in range(first_chunk - 1, last_chunk):
            base = offs[c]
            for j in range(spc):
                samp.append((base, sdi))
                base += sizes[len(samp) - 1]
    r['n_samples_calc'] = len(samp)
    r['samp_head'] = samp[:3]; r['samp_tail'] = samp[-2:]
    r['sizes'] = sizes; r['samp'] = samp
    return r

top = boxes(moov, 8, len(moov))
tracks = []
for t, p, h, sz in top:
    if t == 'trak':
        tr = parse_trak(moov, (t, p, h, sz)); tracks.append(tr)
        print('TRAK', {k: v for k, v in tr.items() if k not in ('sizes', 'samp', 'stsc')})
json.dump([{k: v for k, v in tr.items() if k not in ('sizes', 'samp')} for tr in tracks], open('E:/pxplay/work/out/a64/sollevante_tracks.json', 'w'), indent=1)
vid = [tr for tr in tracks if tr.get('handler') == 'vide']
if vid:
    v = vid[0]; n = v['n_samples']
    for idx in (6000, min(1500, n - 1)):
        if idx < len(v['samp']):
            print('sample', idx, 'offset', v['samp'][idx][0], 'size', v['sizes'][idx])

