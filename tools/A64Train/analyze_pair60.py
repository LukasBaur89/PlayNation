import json, time, hashlib
from pathlib import Path
import numpy as np
from PIL import Image

D = Path('/mnt/f/a64data/pairs/dvb60')
OUT = Path('/mnt/e/pxplay/work/out/a64')
W, H = 2732, 1537
NF = 60
SP_B = W * H * 4
REF_B = W * H * 3 * 2
ref_path = D / 'ref2732_60.rgb'; sp_path = D / 'spatial_base_rgb10_60.bin'
assert ref_path.stat().st_size == NF * REF_B, (ref_path.stat().st_size, NF * REF_B)
assert sp_path.stat().st_size == NF * SP_B, (sp_path.stat().st_size, NF * SP_B)
luma_ref = np.lib.format.open_memmap(D / 'luma_ref_60.npy', mode='w+', dtype=np.float32, shape=(NF, H, W)) if False else None
# collect luma (float32 60*2732*1537=1GB) too big on F? 1GB; keep only downsample per-frame stats + hashes, and selected frames for alignment
frames = []
ref_means = []; sp_means = []
for f in range(NF):
    ro = f * REF_B
    ref = np.fromfile(ref_path, dtype='<u2', count=W * H * 3, offset=ro).reshape(H, W, 3).astype(np.float32) / 65535.0
    rr, rg, rb = ref[..., 0], ref[..., 1], ref[..., 2]
    ry = 0.2627 * rr + 0.6780 * rg + 0.0593 * rb
    del ref, rr, rg, rb
    so = f * SP_B
    pack = np.fromfile(sp_path, dtype='<u4', count=W * H, offset=so).reshape(H, W)
    r10 = (pack & 1023).astype(np.float32) / 1023.0
    g10 = ((pack >> 10) & 1023).astype(np.float32) / 1023.0
    b10 = ((pack >> 20) & 1023).astype(np.float32) / 1023.0
    a2 = ((pack >> 30) & 3)
    sy = 0.2627 * r10 + 0.6780 * g10 + 0.0593 * b10
    res = ry - sy
    rcl = np.clip(res, -0.12, 0.12)
    d = {
        'frame': f, 'id': f'f{f:03d}',
        'ref_luma_mean': round(float(ry.mean()), 6), 'spatial_luma_mean': round(float(sy.mean()), 6),
        'ref_luma_std': round(float(ry.std()), 6), 'spatial_luma_std': round(float(sy.std()), 6),
        'res_mean': round(float(res.mean()), 6), 'res_std': round(float(res.std()), 6),
        'res_abs_mean': round(float(np.abs(res).mean()), 6),
        'res_min': round(float(res.min()), 6), 'res_max': round(float(res.max()), 6),
        'res_clamp_frac': round(float((np.abs(res) > 0.12).mean()), 6),
        'rgb_mean_spatial': [round(float(r10.mean()), 5), round(float(g10.mean()), 5), round(float(b10.mean()), 5)],
        'rgb_mean_ref': [round(float((ref := np.fromfile(ref_path, dtype='<u2', count=W * H * 3, offset=ro).reshape(H, W, 3)[..., c].astype(np.float32) / 65535.0).mean()), 5) for c in range(0)] if False else None,
        'alpha_unique': [int(a2.min()), int(a2.max())],
        'checksum_luma': hashlib.sha256(np.round(sy * 1023).astype(np.uint16).tobytes()).hexdigest()[:16],
        'checksum_ref': hashlib.sha256(np.round(ry * 1023).astype(np.uint16).tobytes()).hexdigest()[:16],
    }
    # ref RGB means via cheaper reload? store from arrays before del: compute now from file (2nd read too expensive) -> skip per-frame RGB, compute aggregate later only if needed
    d.pop('rgb_mean_ref')
    frames.append(d)
    print(f, d['res_abs_mean'], d['res_std'], flush=True)

# Alignment test on sampled frames: aligned residual vs shifted reference (ref frame +1/+2) luma abs residual std
def load_luma_ref(f):
    ref = np.fromfile(ref_path, dtype='<u2', count=W * H * 3, offset=f * REF_B).reshape(H, W, 3).astype(np.float32) / 65535.0
    return 0.2627 * ref[..., 0] + 0.6780 * ref[..., 1] + 0.0593 * ref[..., 2]
def load_luma_sp(f):
    pack = np.fromfile(sp_path, dtype='<u4', count=W * H, offset=f * SP_B).reshape(H, W)
    r = (pack & 1023).astype(np.float32) / 1023.0; g = ((pack >> 10) & 1023).astype(np.float32) / 1023.0; b = ((pack >> 20) & 1023).astype(np.float32) / 1023.0
    return 0.2627 * r + 0.6780 * g + 0.0593 * b
align = []
for f in (5, 25, 40):
    sy = load_luma_sp(f)
    ry0 = load_luma_ref(f)
    a = {}
    for off in (-2, -1, 0, 1, 2):
        ff = min(NF - 1, max(0, f + off))
        ry = ry0 if off == 0 else load_luma_ref(ff)
        a[str(off)] = round(float(np.abs(ry - sy).mean()), 6)
    align.append({'frame': f, 'res_abs_mean_by_ref_offset': a, 'aligned_is_min': a['0'] <= min(a.values())})
    print('align', align[-1], flush=True)
checksums = [x['checksum_luma'] for x in frames]
refsums = [x['checksum_ref'] for x in frames]
rep = {
    'pair': 'dvb60', 'frames': NF, 'frame_bytes_spatial': SP_B, 'frame_bytes_ref': REF_B,
    'frame_order': 'ffmpeg display/PTS order from select n=1500..1559 of DVB 50fps TS; same source frame index for both paths',
    'stream': '1920x1080 yuv420p10le, HEVC Main10 50fps, 20Mbps target, GOP/B-frames (has_b_frames=2), decoded 60 frames = 373248000 B',
    'spatial': 'M1 MTLFXSpatialScaler BGR10A2Unorm/.hdr 1920x1080->2732x1537, 60 frames written, channel_selftest passed',
    'reference': 'same 60 source frames -> RGB48 PQ/BT.2020 full -> Lanczos 2732x1537, 60 frames = 1511670240 B',
    'channel_selftest': 'passed (logical R/G/B/Alpha write->read->pack; raw_hex in export_meta.json)',
    'frame_counts': {'spatial': 60, 'ref': 60},
    'unique_spatial_luma_frames': len(set(checksums)), 'unique_ref_luma_frames': len(set(refsums)),
    'all_finite': all(np.isfinite(float(x['res_std'])) for x in frames),
    'alignment_tests': align,
    'all_alignment_min_at_zero': all(a['aligned_is_min'] for a in align),
    'temporal_residual_abs_mean_between_consecutive': [],
    'per_frame': frames,
    'summary': {
        'res_abs_mean_mean': round(float(np.mean([x['res_abs_mean'] for x in frames])), 6),
        'res_abs_mean_min': round(float(np.min([x['res_abs_mean'] for x in frames])), 6),
        'res_abs_mean_max': round(float(np.max([x['res_abs_mean'] for x in frames])), 6),
        'res_std_mean': round(float(np.mean([x['res_std'] for x in frames])), 6),
        'clamp_frac_mean': round(float(np.mean([x['res_clamp_frac'] for x in frames])), 6),
        'alpha_range': [int(min(x['alpha_unique'][0] for x in frames)), int(max(x['alpha_unique'][1] for x in frames))],
    }
}
# temporal residual changes consecutive
for a, b in zip(frames[:-1], frames[1:]):
    rep['temporal_residual_abs_mean_between_consecutive'].append(round(abs(a['res_abs_mean'] - b['res_abs_mean']), 6))
(OUT / 'dvb60_pair_stats.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
(D / 'pair_stats60.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('SUMMARY', json.dumps(rep['summary'], indent=1))
print('UNIQ', rep['unique_spatial_luma_frames'], rep['unique_ref_luma_frames'], 'ALIGN', rep['all_alignment_min_at_zero'])
