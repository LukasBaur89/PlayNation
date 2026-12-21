import json, time
from pathlib import Path
import numpy as np
from PIL import Image

D = Path('/mnt/f/a64data/pairs/dvb_f25')
OUT = Path('/mnt/e/pxplay/work/out/a64')
W, H = 2732, 1537
pack = np.fromfile(D / 'spatial_base_rgb10.bin', dtype='<u4').reshape(H, W)
r10 = (pack & 1023).astype(np.float32) / 1023.0
g10 = ((pack >> 10) & 1023).astype(np.float32) / 1023.0
b10 = ((pack >> 20) & 1023).astype(np.float32) / 1023.0
a2 = ((pack >> 30) & 3).astype(np.float32)
ref = np.fromfile(D / 'ref2732.rgb', dtype='<u2').reshape(H, W, 3).astype(np.float32) / 65535.0
rr, rg, rb = ref[..., 0], ref[..., 1], ref[..., 2]

def st(x):
    return {'min': round(float(x.min()), 5), 'max': round(float(x.max()), 5), 'mean': round(float(x.mean()), 5), 'std': round(float(x.std()), 5)}

# Rec.2020 luma in PQ RGB domain (working domain: PQ code RGB, no EOTF linearization; matches shipping intermediates with px.hdrLinear off)
def luma(r, g, b):
    return 0.2627 * r + 0.6780 * g + 0.0593 * b
sp_y = luma(r10, g10, b10); ref_y = luma(rr, rg, rb)
res = (ref_y - sp_y).astype(np.float32)
res_cl = np.clip(res, -0.12, 0.12)

def save_png(arr, path):
    a = np.clip(arr, 0.0, 1.0)
    img = Image.fromarray((a * 255.0 + 0.5).astype(np.uint8))
    img.save(path)

save_png(np.stack([rr, rg, rb], axis=-1), D / 'ref2732_preview.png')
save_png(np.stack([r10, g10, b10], axis=-1), D / 'spatial_base_preview.png')
save_png(np.stack([np.clip(0.5 + res * 4.0, 0, 1)] * 3, axis=-1), D / 'residual_x4_preview.png')

rep = {
    'pair': 'dvb_f25 (DVB_2160p50_HDR_with_2094-10_DM.ts frame at 0.5s / first select frame)',
    'source': 'DVB HDR test content PQ10 2160p50, CC BY 4.0 (EBU; attribution Frans de Jong/BBC/DVB)',
    'spatial_config_shipping_default': 'MTLFXSpatialScaler input/output BGR10A2Unorm, mode .hdr, 1920x1080 -> 2732x1537',
    'simulated_remote_play_stream': '4K reference downscaled to 1920x1080 (Lanczos), yuv420p10le, HEVC 10-bit 20Mbps target, decoded one frame (x265 I-frame actual tiny size)',
    'reference': '4K source frame -> RGB48 PQ BT.2020 full-range (scale bt2020/full) -> Lanczos 2732x1537',
    'frame_alignment': 'same source frame selected and decoded on both paths; exact index to be locked for multi-frame clip',
    'spatial_rgb_stats': {'r': st(r10), 'g': st(g10), 'b': st(b10), 'a': st(a2)},
    'ref_rgb_stats': {'r': st(rr), 'g': st(rg), 'b': st(rb)},
    'luma_spatial': st(sp_y), 'luma_ref': st(ref_y), 'residual_raw': st(res), 'residual_clamped': st(res_cl),
    'residual_abs_mean': round(float(np.abs(res).mean()), 6), 'residual_nonzero_frac': round(float((np.abs(res) > 1e-5).mean()), 4),
    'residual_fraction_clamped': round(float((np.abs(res) > 0.12).mean()), 4),
    'previews': ['ref2732_preview.png', 'spatial_base_preview.png', 'residual_x4_preview.png'],
    'note': 'Erster technischer Export; keine Qualitaets-/Trainingsfreigabe, kein Volltraining. Nur ein Frame, 8-bit-PNG-Vorschau.',
}
(OUT / 'dvb_f25_pair_stats.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print(json.dumps(rep, indent=1))
