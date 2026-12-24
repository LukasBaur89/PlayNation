import numpy as np, json, hashlib
p = '/mnt/f/a64data/tmp_regen/sollevante_bt2020.rgb'
W, H = 3840, 2160
st = {'frames': 12, 'size': [W, H], 'min': 1.0, 'max': 0.0, 'sum_mean': 0.0, 'frac0_max': 0.0, 'frac1_max': 0.0, 'per_frame_mean': []}
h = hashlib.sha256()
with open(p, 'rb') as f:
    for i in range(12):
        b = f.read(W * H * 6); h.update(b)
        a = np.frombuffer(b, dtype='<u2').reshape(H, W, 3).astype(np.float32) / 65535.0
        s = a[::4, ::4]
        st['min'] = min(st['min'], float(a.min())); st['max'] = max(st['max'], float(a.max()))
        m = float(a.mean()); st['sum_mean'] += m; st['per_frame_mean'].append(round(m, 5))
        st['frac0_max'] = max(st['frac0_max'], float((a <= 1e-6).mean())); st['frac1_max'] = max(st['frac1_max'], float((a >= 0.99999).mean()))
st['mean'] = st['sum_mean'] / 12; st.pop('sum_mean')
audit = {'source': 'netflix_sollevante', 'source_file': 'SolLevante/hdr10/SolLevante_HDR10_r2020_ST2084_UHD_24fps_1000nit.mov',
         'source_format': 'ProRes 4444 XQ (ap4x), yuv444p12le, 3840x2160, 24fps, color_space=bt2020nc, transfer=smpte2084, primaries=bt2020, 6314 frames',
         'frames': list(range(2160, 2172)), 'extraction': 'HTTP Range via ffmpeg -ss 90.0 -frames:v 12; scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le (PQ-Codes, full range)',
         'frame_stats': st, 'output_sha256': h.hexdigest(), 'output_bytes': 597196800, 'note': 'Quelle bereits BT.2020/PQ (HDR10 1000nit Master); keine P3-Konvertierung noetig'}
open('/mnt/e/pxplay/work/out/a64/a64_22_sollevante_color_audit.json', 'w').write(json.dumps(audit, indent=1))
print(json.dumps(audit['frame_stats'])); print('sha', audit['output_sha256'][:16])
