"""A64.8/A64.20c: Deterministische Offline-Datenpipeline + harte Validierung.
A64.20c-Korrektur: 10-Bit-Video-Range-Normalisierung der Stream-YUV-Rohcodes repariert
(vorher *1023 auf Rohcodes 0..1023 -> binneres Clipping-Muster; legacy_bad_yuv_normalization).
Kein Training, kein CoreML-Export, kein Shipping. Erzeugt Manifest/Konfiguration/Frame-Mapping/
Validierungsbericht + SHA256SUMS; optional --materialize-dir (standardmaessig AUS).
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

W, H = 1920, 1080; OW, OH = 2732, 1537; LOWW, LOWH = 960, 540
YBYTES = W * H * 2; CCE = (W // 2) * (H // 2) * 2; FRAME_IN = YBYTES + 2 * CCE
REF_FRAME_BYTES = OW * OH * 3 * 2; SP_FRAME_BYTES = OW * OH * 4
RES = 0.12; NF = 60
P010_INV_SCALE = 65535.0 / 64.0   # 1023.984375: R16Unorm-Sample = (code<<6)/65535 -> code = sample*65535/64
SHIPPING_SHADER_SCALE = 1023.0    # px_yuv_to_rgba (Shipping, unveraendert): sample*1023.0 (0,1 % Naeherung)
TENSOR_COLOR_RANGE = 'video_limited_10bit'


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def bilinear_resize(a, out_h, out_w):
    """float32 [H,W] -> [out_h,out_w], align_corners=False half-pixel bilinear (wie torch interpolate)."""
    a = np.asarray(a, dtype=np.float32); ih, iw = a.shape
    fy = (np.arange(out_h, dtype=np.float32) + 0.5) * (ih / out_h) - 0.5
    fx = (np.arange(out_w, dtype=np.float32) + 0.5) * (iw / out_w) - 0.5
    y0 = np.floor(fy).astype(np.int32); x0 = np.floor(fx).astype(np.int32)
    wy = (fy - y0).astype(np.float32); wx = (fx - x0).astype(np.float32)
    y1 = np.clip(y0 + 1, 0, ih - 1); x1 = np.clip(x0 + 1, 0, iw - 1)
    y0 = np.clip(y0, 0, ih - 1); x0 = np.clip(x0, 0, iw - 1)
    top = a[y0[:, None], x0[None, :]] * (1 - wx)[None, :] + a[y0[:, None], x1[None, :]] * wx[None, :]
    bot = a[y1[:, None], x0[None, :]] * (1 - wx)[None, :] + a[y1[:, None], x1[None, :]] * wx[None, :]
    return (top * (1 - wy)[:, None] + bot * wy[:, None]).astype(np.float32)


def pixel_unshuffle2(a):
    h, w = a.shape; assert h % 2 == 0 and w % 2 == 0
    return a.reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(h // 2, w // 2, 4).transpose(2, 0, 1).copy()


def luma_yprime(rgb):
    # BT.2020 NCL Y' auf PQ-kodiertem RGB (float32); Matrix identisch zu px_yuv_to_rgba
    return (0.2627 * rgb[..., 0] + 0.6780 * rgb[..., 1] + 0.0593 * rgb[..., 2]).astype(np.float32)


# --- A64.20c: 10-Bit-Video-Range-Abbildung in Code-Domaene (Rohcodes 0..1023, yuv420p10le untere 10 Bit) ---
def y10_to_range(code):
    """Video-Range Y-Code (64..940) -> Y' (0..1)."""
    return (np.asarray(code, dtype=np.float32) - np.float32(64.0)) / np.float32(876.0)


def c10_to_range(code):
    """Video-Range Cb/Cr-Code (64..960, Neutral 512) -> Chroma (-0.5..+0.5)."""
    return (np.asarray(code, dtype=np.float32) - np.float32(512.0)) / np.float32(896.0)


def yuv10_codes_to_rgb(Y, U, V):
    """Y [H,W], U/V [H/2,W/2] als 10-Bit-Video-Range-Codes -> (Yprime, rgb 0..1) mit Chroma-Bilinear."""
    yy = y10_to_range(Y)
    cb = c10_to_range(bilinear_resize(U, H, W))
    cr = c10_to_range(bilinear_resize(V, H, W))
    r = np.clip(yy + 1.4746 * cr, 0.0, 1.0)
    g = np.clip(yy - 0.1646 * cb - 0.5714 * cr, 0.0, 1.0)
    b = np.clip(yy + 1.8814 * cb, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return luma_yprime(rgb), rgb


def split_stream_planes(raw_u16):
    Y = raw_u16[:W * H].reshape(H, W).astype(np.float32)
    U = raw_u16[W * H:W * H + (W // 2) * (H // 2)].reshape(H // 2, W // 2).astype(np.float32)
    V = raw_u16[W * H + (W // 2) * (H // 2):].reshape(H // 2, W // 2).astype(np.float32)
    return Y, U, V


def decode_stream_frame(raw_u16):
    """A64.20c-korrigiert: yuv420p10le-Rohcodes -> Y' (BT.2020 NCL auf PQ-RGB, Chroma bilinear).
    A64-Pre-Kernel nutzt exakt diese Code-Domaene (P010-Sample * 65535/64 = code)."""
    Y, U, V = split_stream_planes(raw_u16)
    return yuv10_codes_to_rgb(Y, U, V)


def decode_stream_frame_shaderref(raw_u16, code_factor):
    """Pixelweise Referenz der App-Shader-Dekodierung:
    ffmpeg-Code -> P010-Wort (code<<6) -> R16Unorm-Sample (wort/65535) -> Shader
    yy=(sample*code_factor-64)/876, cb=(sample*code_factor-512)/896 ... (Chromabilinear auf normierten Werten).
    code_factor=65535/64 (1023.984375) = A64-Pre-Kernel (exakt), 1023.0 = Shipping px_yuv_to_rgba."""
    word = (raw_u16.astype(np.uint32) << 6) & 0xFFFF
    norm = word.astype(np.float32) / np.float32(65535.0)
    Yn = norm[:W * H].reshape(H, W)
    Un = norm[W * H:W * H + (W // 2) * (H // 2)].reshape(H // 2, W // 2)
    Vn = norm[W * H + (W // 2) * (H // 2):].reshape(H // 2, W // 2)
    f = np.float32(code_factor)
    yy = (Yn * f - np.float32(64.0)) / np.float32(876.0)
    cb = (bilinear_resize(Un, H, W) * f - np.float32(512.0)) / np.float32(896.0)
    cr = (bilinear_resize(Vn, H, W) * f - np.float32(512.0)) / np.float32(896.0)
    r = np.clip(yy + 1.4746 * cr, 0.0, 1.0)
    g = np.clip(yy - 0.1646 * cb - 0.5714 * cr, 0.0, 1.0)
    b = np.clip(yy + 1.8814 * cb, 0.0, 1.0)
    return luma_yprime(np.stack([r, g, b], axis=-1))


def decode_range_unit_checks():
    """Harte Einheitentests der Video-Range-Abbildung (A64.20c-Tabelle)."""
    y64 = float(y10_to_range(64)); y940 = float(y10_to_range(940))
    c512 = float(c10_to_range(512)); c64 = float(c10_to_range(64)); c960 = float(c10_to_range(960))
    p010 = []
    for code in (53, 64, 512, 735, 940, 960, 1019):
        word = (int(code) << 6) & 0xFFFF
        sample = np.float32(word) / np.float32(65535.0)
        back = float(sample) * P010_INV_SCALE
        p010.append({'code': code, 'word': word, 'sample': float(sample), 'code_back': back, 'err': back - code})
    return {
        'Y64_to_0': y64, 'Y940_to_1': y940, 'C512_to_0': c512, 'C64_to_minus0.5': c64, 'C960_to_plus0.5': c960,
        'checks': {'Y64': abs(y64) < 1e-7, 'Y940': abs(y940 - 1.0) < 1e-6, 'C512': abs(c512) < 1e-7,
                   'C64': abs(c64 + 0.5) < 1e-6, 'C960': abs(c960 - 0.5) < 1e-6},
        'p010_roundtrip': p010,
    }


def decode_spatial_frame(pack):
    r = ((pack & 1023).astype(np.float32)) / 1023.0
    g = (((pack >> 10) & 1023).astype(np.float32)) / 1023.0
    b = (((pack >> 20) & 1023).astype(np.float32)) / 1023.0
    a = ((pack >> 30) & 3).astype(np.uint8)
    return luma_yprime(np.stack([r, g, b], axis=-1)), (int(a.min()), int(a.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--repo-root', required=True)
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--materialize-dir', default=None)
    ap.add_argument('--frames', type=int, default=NF)
    ap.add_argument('--clip-id', default='dvb60')
    ap.add_argument('--split', default='fixture_regression')
    ap.add_argument('--source-start', type=int, default=1500)
    ap.add_argument('--source-fps', type=float, default=50.0)
    ap.add_argument('--color-range', default='video')
    ap.add_argument('--source-json', default=None)  # A64.23: optionale Metadaten-Overrides (Quelle, Fenster-Mapping); keine Validierungsaenderung
    a = ap.parse_args()
    data = Path(a.data_root); repo = Path(a.repo_root); outroot = Path(a.out_root)
    run_id = time.strftime('%Y%m%d_%H%M%S'); outdir = outroot / ('a648_' + run_id); outdir.mkdir(parents=True, exist_ok=True)
    checks = []
    def check(name, ok, detail=''):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        if not ok: raise RuntimeError('VALIDATION FAIL: %s %s' % (name, detail))
    check('color_range_video_limited', a.color_range == 'video', 'color-range=%s (nur Video/Limited 10-bit freigegeben)' % a.color_range)
    unit = decode_range_unit_checks()
    for k, v in unit['checks'].items(): check('unit_' + k, v, str(unit))
    check('unit_p010_roundtrip', all(abs(x['err']) < 5e-3 for x in unit['p010_roundtrip']), json.dumps(unit['p010_roundtrip']))
    profile_path = repo / 'tools/A64Train/v1_data_profile.json'
    addendum_path = repo / 'tools/A64Train/v1_schema_addendum1.md'
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    check('profile_schema', profile.get('schema') == 'pylux.a64.v1.data_profile' and profile.get('version') == '1.0-frozen')
    check('addendum_present', addendum_path.exists())
    ts = profile['tensor_schema']
    check('tensor_shapes', ts['input_shape'] == [1, 5, 540, 960] and ts['target_shape'] == [1, 4, 540, 960] and ts['output_shape'] == [1, 5, 540, 960])
    check('dtypes_fp16', ts['input_dtype'] == 'float16' and ts['target_dtype'] == 'float16')
    src_files = {'stream_yuv': data / 'stream60_comp.yuv', 'reference_rgb48': data / 'ref2732_60.rgb',
                 'spatial_rgb10': data / 'spatial_base_rgb10_60.bin', 'export_meta': data / 'export_meta.json'}
    for k, p in src_files.items(): check('source_exists_' + k, p.exists(), str(p))
    sizes = {k: p.stat().st_size for k, p in src_files.items()}
    check('sizes_stream', sizes['stream_yuv'] == a.frames * FRAME_IN, str(sizes['stream_yuv']))
    check('sizes_ref', sizes['reference_rgb48'] == a.frames * REF_FRAME_BYTES, str(sizes['reference_rgb48']))
    check('sizes_spatial', sizes['spatial_rgb10'] == a.frames * SP_FRAME_BYTES, str(sizes['spatial_rgb10']))
    sha_src = {k: sha256_file(p) for k, p in src_files.items()}
    emeta = json.loads(src_files['export_meta'].read_text(encoding='utf-8'))
    check('spatial_export_frames', emeta.get('frames_written') == a.frames and emeta.get('ok') is True)
    check('spatial_channel_selftest', bool((emeta.get('channel_selftest') or {}).get('passed')))
    check('spatial_config_shipping', 'BGR10A2Unorm' in emeta.get('config', '') and 'HDR' in emeta.get('config', ''))
    source_manifest = {
        'source_dataset': 'DVB HDR test content with 2094-10 dynamic mapping metadata',
        'source_file': 'DVB_2160p50_HDR_with_2094-10_DM.ts (F:/a64data/raw/dvb/)',
        'license': 'CC BY 4.0 (EBU licensor; attribution Frans de Jong/EBU, Andrew Cotton/BBC, DVB)',
        'license_scope': 'fixture/test dataset; attribution required', 'commercial_training_allowed': True,
        'color_space': 'BT.2020nc', 'transfer_function': 'SMPTE_ST_2084_PQ (PQ10)', 'range': 'Video/Limited (YUV 10-bit)',
        'range_contract': TENSOR_COLOR_RANGE, 'bit_depth': 10, 'pixel_format': 'yuv420p10le (ffmpeg raw, lower 10 bits)',
        'clip_id': a.clip_id, 'split': a.split, 'source_fps': a.source_fps,
        'source_frame_start': a.source_start, 'source_frame_end': a.source_start + a.frames - 1,
        'frame_mapping': 'index 0..%d = source frames %d..%d (%g fps PTS/display order)' % (a.frames - 1, a.source_start, a.source_start + a.frames - 1, a.source_fps),
        'allowed_fixture': True, 'for_training_now': False,
        'pipeline_version': 'A64.20c-fixed-yuv10-normalization',
        'stream_decode': 'code-domain: yy=(Y-64)/876, cb=(Cb-512)/896, cr=(Cr-512)/896; BT.2020 NCL; RGB clip 0..1; Yprime=0.2627R+0.678G+0.0593B',
        'spatial_decode': 'RGB10 packed R|G<<10|B<<20, channel/1023; Yprime same matrix',
    }
    if a.source_json:
        source_manifest.update(json.loads(Path(a.source_json).read_text(encoding='utf-8')))
        source_manifest['source_json_overrides_sha256'] = sha256_file(Path(a.source_json))
    fs = open(src_files['stream_yuv'], 'rb'); fr = open(src_files['reference_rgb48'], 'rb'); fp = open(src_files['spatial_rgb10'], 'rb')
    f_in = open(src_files['stream_yuv'], 'rb'); f_ref = open(src_files['reference_rgb48'], 'rb'); f_sp = open(src_files['spatial_rgb10'], 'rb')
    frame_records = []; ref_ds_l = []; sp_ds_l = []
    stream_hist = np.zeros(32, dtype=np.int64); guide_hist = np.zeros(32, dtype=np.int64); target_hist = np.zeros(32, dtype=np.int64)
    shader_parity = {'n_frames_checked': 0, 'a64_pre_max_abs': 0.0, 'ship_shader_max_abs': 0.0, 'ship_shader_mean_abs_sum': 0.0,
                     'a64_pre_mean_abs_sum': 0.0, 'a64_pre_factor': P010_INV_SCALE, 'ship_shader_factor': SHIPPING_SHADER_SCALE}
    stream_stats_all = {'min': 1e9, 'max': -1e9, 'sum_mean': 0.0, 'sum_std': 0.0, 'n': 0, 'clip_low_frac_sum': 0.0, 'clip_high_frac_sum': 0.0,
                        'rgb_clip_any_frac_sum': 0.0, 'unique_fp16_min': 1 << 30, 'top2_frac_max': 0.0, 'corr_min': 1.0, 'corr_sum': 0.0}
    out_mat = Path(a.materialize_dir) if a.materialize_dir else None
    if out_mat: out_mat.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i in range(a.frames):
        sraw = f_in.read(FRAME_IN)
        rraw = np.frombuffer(f_ref.read(REF_FRAME_BYTES), dtype='<u2').reshape(OH, OW, 3)
        spack = np.frombuffer(f_sp.read(SP_FRAME_BYTES), dtype='<u4').reshape(OH, OW)
        check('frame_read_%03d' % i, len(sraw) == FRAME_IN, 'short stream read')
        raw16 = np.frombuffer(sraw, dtype='<u2')
        y_raw = raw16[:W * H]; u_raw = raw16[W * H:W * H + (W // 2) * (H // 2)]; v_raw = raw16[W * H + (W // 2) * (H // 2):]
        ymax = int(max(y_raw.max(), u_raw.max(), v_raw.max()))
        check('yuv10_range_%03d' % i, ymax <= 1023 and int(min(y_raw.min(), u_raw.min(), v_raw.min())) >= 0, '10-bit overflow max=%d' % ymax)
        # Farbbereich: Video/Limited 10-bit (64..940 nominal Y, 64..960 nominal C); leichte Overshoots durch Codec zulaessig,
        # Vollbereich (0..1023 breit genutzt) wird verworfen.
        ymin = int(y_raw.min()); ymx = int(y_raw.max()); cmn = int(min(u_raw.min(), v_raw.min())); cmx = int(max(u_raw.max(), v_raw.max()))
        full_range_like = (ymin <= 2 and ymx >= 1010) or (cmn <= 2 and cmx >= 1010)
        check('range_not_full_%03d' % i, not full_range_like, 'Y %d..%d C %d..%d' % (ymin, ymx, cmn, cmx))
        Yc, Uc, Vc = split_stream_planes(raw16)
        stream_y, stream_rgb = decode_stream_frame(raw16)
        check('stream_finite_%03d' % i, bool(np.isfinite(stream_y).all()))
        check('stream_shape_%03d' % i, stream_y.shape == (H, W) and stream_rgb.shape == (H, W, 3))
        # Shader-Paritaet (pixelweise) auf Frame 0 und letztem Frame
        if i == 0 or i == a.frames - 1:
            ref_pre = decode_stream_frame_shaderref(raw16, P010_INV_SCALE)
            ref_ship = decode_stream_frame_shaderref(raw16, SHIPPING_SHADER_SCALE)
            dp = np.abs(stream_y - ref_pre); ds = np.abs(stream_y - ref_ship)
            dmax_p = float(dp.max()); dmax_s = float(ds.max())
            check('shader_parity_a64pre_%03d' % i, dmax_p < 1e-4, 'max=%.3g mean=%.3g' % (dmax_p, float(dp.mean())))
            shader_parity['n_frames_checked'] += 1
            shader_parity['a64_pre_max_abs'] = max(shader_parity['a64_pre_max_abs'], dmax_p)
            shader_parity['a64_pre_mean_abs_sum'] += float(dp.mean())
            shader_parity['ship_shader_max_abs'] = max(shader_parity['ship_shader_max_abs'], dmax_s)
            shader_parity['ship_shader_mean_abs_sum'] += float(ds.mean())
        ref = rraw.astype(np.float32) / 65535.0
        check('ref_finite_%03d' % i, bool(np.isfinite(ref).all()) and float(ref.min()) >= 0.0 and float(ref.max()) <= 1.0)
        ref_y = luma_yprime(ref)
        sp_y, arange = decode_spatial_frame(spack)
        check('spatial_finite_%03d' % i, bool(np.isfinite(sp_y).all()) and arange == (3, 3), 'alpha=%s' % (arange,))
        tgt_hi = np.clip(ref_y - sp_y, -RES, RES)
        tgt_low = pixel_unshuffle2(bilinear_resize(tgt_hi, H, W)).astype(np.float16)
        in4 = pixel_unshuffle2(stream_y)
        guide = bilinear_resize(sp_y, LOWH, LOWW)
        inp = np.concatenate([in4, guide[None, ...]], axis=0).astype(np.float16)
        check('input_shape_%03d' % i, inp.shape == (5, LOWH, LOWW) and inp.dtype == np.float16)
        check('target_shape_%03d' % i, tgt_low.shape == (4, LOWH, LOWW) and tgt_low.dtype == np.float16)
        check('input_finite_%03d' % i, bool(np.isfinite(inp).all()))
        check('guide_finite_%03d' % i, bool(np.isfinite(guide).all()) and float(guide.min()) >= 0.0 and float(guide.max()) <= 1.0)
        check('target_finite_range_%03d' % i, bool(np.isfinite(tgt_low).all()) and float(np.abs(tgt_low.astype(np.float32)).max()) <= RES + 2e-4, 'max=%.5f' % float(np.abs(tgt_low.astype(np.float32)).max()))
        res_abs = float(np.abs(tgt_low.astype(np.float32)).mean()); check('target_nonzero_%03d' % i, res_abs > 1e-5)
        # A64.20c harte Stream-Kanal-Validierung
        syf = stream_y.reshape(-1)
        s_min = float(syf.min()); s_max = float(syf.max()); s_mean = float(syf.mean()); s_std = float(syf.std())
        clip_low = float((syf <= 1e-6).mean()); clip_high = float((syf >= 1.0 - 1e-6).mean())
        rgb_clip_any = float(((stream_rgb <= 1e-6) | (stream_rgb >= 1.0 - 1e-6)).mean())
        ch0 = inp[0]
        vals, cnts = np.unique(ch0, return_counts=True)
        n_unique = int(vals.size)
        top2 = float(np.sort(cnts)[-2:].sum()) / float(ch0.size)
        # Korrelation Stream-Y' (1080p) mit Guide (hochskaliert)
        guide_up = bilinear_resize(guide, H, W)
        gflat = guide_up.reshape(-1); denom = float(np.std(syf) * np.std(gflat))
        corr = float(np.mean((syf - syf.mean()) * (gflat - gflat.mean())) / denom) if denom > 1e-9 else 0.0
        check('stream_mean_plausible_%03d' % i, 0.05 < s_mean < 0.95, 'mean=%.4f' % s_mean)
        check('stream_std_plausible_%03d' % i, s_std > 0.03, 'std=%.4f' % s_std)
        check('stream_clip_mass_low_%03d' % i, (clip_low + clip_high) < 0.05, 'low=%.4f high=%.4f' % (clip_low, clip_high))
        check('stream_unique_fp16_%03d' % i, n_unique >= 512, 'unique=%d' % n_unique)
        check('stream_top2_not_degenerate_%03d' % i, top2 < 0.25, 'top2=%.4f' % top2)
        check('stream_guide_corr_%03d' % i, corr >= 0.95, 'corr=%.4f' % corr)
        check('guide_std_plausible_%03d' % i, float(guide.std()) > 0.03, 'std=%.4f' % float(guide.std()))
        stream_stats_all['min'] = min(stream_stats_all['min'], s_min); stream_stats_all['max'] = max(stream_stats_all['max'], s_max)
        stream_stats_all['sum_mean'] += s_mean; stream_stats_all['sum_std'] += s_std; stream_stats_all['n'] += 1
        stream_stats_all['clip_low_frac_sum'] += clip_low; stream_stats_all['clip_high_frac_sum'] += clip_high
        stream_stats_all['rgb_clip_any_frac_sum'] += rgb_clip_any
        stream_stats_all['unique_fp16_min'] = min(stream_stats_all['unique_fp16_min'], n_unique)
        stream_stats_all['top2_frac_max'] = max(stream_stats_all['top2_frac_max'], top2)
        stream_stats_all['corr_min'] = min(stream_stats_all['corr_min'], corr); stream_stats_all['corr_sum'] += corr
        stream_hist += np.histogram(inp[:4].astype(np.float32), bins=32, range=(0.0, 1.0))[0]
        guide_hist += np.histogram(guide.astype(np.float32), bins=32, range=(0.0, 1.0))[0]
        target_hist += np.histogram(tgt_low.astype(np.float32), bins=32, range=(-RES, RES))[0]
        h_in = hashlib.sha256(inp.tobytes()).hexdigest(); h_tg = hashlib.sha256(tgt_low.tobytes()).hexdigest()
        rec = {'frame_id': i, 'source_frame_index': a.source_start + i, 'stream_offset_bytes': i * FRAME_IN,
               'ref_offset_bytes': i * REF_FRAME_BYTES, 'spatial_offset_bytes': i * SP_FRAME_BYTES,
               'stream_y_min': ymin, 'stream_y_max': ymx, 'stream_c_min': cmn, 'stream_c_max': cmx,
               'stream_yprime_min': round(s_min, 6), 'stream_yprime_max': round(s_max, 6), 'stream_yprime_mean': round(s_mean, 6), 'stream_yprime_std': round(s_std, 6),
               'stream_clip_low_frac': round(clip_low, 6), 'stream_clip_high_frac': round(clip_high, 6), 'rgb_clip_any_frac': round(rgb_clip_any, 6),
               'input_ch0_unique_fp16': n_unique, 'input_ch0_top2_frac': round(top2, 5), 'stream_guide_corr': round(corr, 5),
               'guide_min': float(guide.min()), 'guide_mean': round(float(guide.mean()), 6), 'guide_std': round(float(guide.std()), 6), 'guide_max': float(guide.max()),
               'input_sha256': h_in, 'target_sha256': h_tg,
               'input_min': float(inp.min()), 'input_max': float(inp.max()),
               'target_abs_mean': round(res_abs, 6), 'target_min': float(tgt_low.min()), 'target_max': float(tgt_low.max()),
               'residual_clamped_frac': round(float((np.abs(ref_y - sp_y) > RES).mean()), 6)}
        frame_records.append(rec)
        ref_ds_l.append(bilinear_resize(ref_y, OH // 4, OW // 4)); sp_ds_l.append(bilinear_resize(sp_y, OH // 4, OW // 4))
        if out_mat:
            np.save(out_mat / ('input_%03d.npy' % i), inp); np.save(out_mat / ('target_%03d.npy' % i), tgt_low)
        if (i + 1) % 10 == 0: print('frame', i + 1, '/', a.frames, 'res_abs', round(res_abs, 6), 'corr', round(corr, 4), flush=True)
    for f in (fs, fr, fp, f_in, f_ref, f_sp): f.close()
    check('all_frames_present', len(frame_records) == a.frames and len({r['frame_id'] for r in frame_records}) == a.frames)
    check('unique_input', len({r['input_sha256'] for r in frame_records}) == a.frames)
    check('unique_target', len({r['target_sha256'] for r in frame_records}) == a.frames)
    align_pass = 0; worst = -1.0
    for i in range(a.frames):
        al = float(np.abs(ref_ds_l[i] - sp_ds_l[i]).mean()); nb = []
        if i > 0: nb.append(float(np.abs(ref_ds_l[i - 1] - sp_ds_l[i]).mean()))
        if i + 1 < a.frames: nb.append(float(np.abs(ref_ds_l[i + 1] - sp_ds_l[i]).mean()))
        ok = all(al < v for v in nb); worst = max(worst, al - min(nb) if nb else 0.0)
        frame_records[i]['align_abs_mean'] = round(al, 6); frame_records[i]['align_neighbors'] = [round(x, 6) for x in nb]
        frame_records[i]['align_ok'] = ok
        if ok: align_pass += 1
    check('frame_alignment_all', align_pass == a.frames, '%d/%d' % (align_pass, a.frames))
    n = max(1, stream_stats_all['n'])
    stats = {
        'stream_yprime': {'min': stream_stats_all['min'], 'max': stream_stats_all['max'], 'mean': stream_stats_all['sum_mean'] / n,
                          'std': stream_stats_all['sum_std'] / n, 'clip_low_frac': stream_stats_all['clip_low_frac_sum'] / n,
                          'clip_high_frac': stream_stats_all['clip_high_frac_sum'] / n, 'rgb_clip_any_frac': stream_stats_all['rgb_clip_any_frac_sum'] / n,
                          'unique_fp16_ch0_min': stream_stats_all['unique_fp16_min'], 'top2_frac_max': stream_stats_all['top2_frac_max'],
                          'corr_guide_min': stream_stats_all['corr_min'], 'corr_guide_mean': stream_stats_all['corr_sum'] / n},
        'hists': {'stream_channels_0_3_32bin_0_1': stream_hist.tolist(), 'guide_32bin_0_1': guide_hist.tolist(),
                  'target_32bin_minus0.12_0.12': target_hist.tolist(), 'range_spec': {'stream': [0.0, 1.0], 'target': [-RES, RES]}},
        'shader_parity': {'frames_checked': shader_parity['n_frames_checked'], 'a64_pre_max_abs': shader_parity['a64_pre_max_abs'],
                          'a64_pre_mean_abs': shader_parity['a64_pre_mean_abs_sum'] / max(1, shader_parity['n_frames_checked']),
                          'ship_shader_max_abs': shader_parity['ship_shader_max_abs'],
                          'ship_shader_mean_abs': shader_parity['ship_shader_mean_abs_sum'] / max(1, shader_parity['n_frames_checked']),
                          'a64_pre_factor': P010_INV_SCALE, 'ship_shader_factor': SHIPPING_SHADER_SCALE,
                          'note': 'A64-Pre-Kernel nutzt Faktor 65535/64=1023.984375 (exakte Code-Domaene, deckt sich mit Python); Shipping px_yuv_to_rgba nutzt unveraendert 1023.0 (0,1%-Naeherung, 6572 unangetastet)'},
    }
    model_val = None
    try:
        import torch
        sys.path.insert(0, str(Path(repo) / 'tools/A64Train')); sys.path.insert(0, str(Path(repo) / 'ml_a64'))
        import importlib.util
        mp = Path('/mnt/e/pxplay/work/ml_a64/a64_model_v1.py')
        if not mp.exists(): raise FileNotFoundError(mp)
        spec = importlib.util.spec_from_file_location('a64_model_v1', str(mp)); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        net = mod.A64ResidualV1().eval(); net.load_state_dict(torch.load('/mnt/e/pxplay/work/ml_a64/A64ResidualV1_init.pt', map_location='cpu'))
        with torch.no_grad():
            x = torch.from_numpy(np.load(out_mat / 'input_000.npy') if out_mat and (out_mat / 'input_000.npy').exists() else np.zeros((5, LOWH, LOWW), dtype=np.float16)).float()[None]
            o = net(x); res = o[:, :4]; mask = o[:, 4:5]; eff = mask * res
            model_val = {'output_shape': list(o.shape), 'finite': bool(torch.isfinite(o).all()),
                         'residual_max_abs': float(res.abs().max()), 'mask_min': float(mask.min()), 'mask_max': float(mask.max()),
                         'effective_max_abs': float(eff.abs().max()),
                         'addendum_formula_ok': bool(torch.isfinite(o).all() and float(res.abs().max()) <= RES + 1e-3 and float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0),
                         'note': 'nur Schema-Check mit ungetrainten Init-Gewichten, keine Qualitaetsaussage'}
        check('model_output_mask_schema', model_val['output_shape'] == [1, 5, LOWH, LOWW] and model_val['addendum_formula_ok'], json.dumps(model_val))
    except Exception as e:
        model_val = {'skipped': str(e)}
    manifest = {
        'run_id': run_id, 'schema': 'pylux.a64.pipeline_run', 'profile': {'file': str(profile_path), 'sha256': sha256_file(profile_path), 'version': profile['version']},
        'addendum_sha256': sha256_file(addendum_path), 'source': source_manifest,
        'source_files_sha256': sha_src, 'source_sizes': sizes,
        'frames': {'count': a.frames, 'frame_mapping': source_manifest['frame_mapping'],
                   'split': a.split, 'clip_id': a.clip_id, 'records': frame_records},
        'materialize_dir': str(out_mat) if out_mat else None,
        'unit_checks': unit,
        'statistics': stats,
        'determinism': {'resize': 'half-pixel bilinear align_corners=False (torch-equivalent)', 'luma': 'BT.2020 NCL Yprime on PQ RGB',
                        'stream_decode': 'A64.20c code-domain: yy=(Y-64)/876, cb=(Cb-512)/896, cr=(Cr-512)/896; RGB clamp 0..1',
                        'yuv_to_rgb': 'BT.2020 matrix, tenBit=1; einheitlich zu App-A64-Pre-Kernel (exakte Code-Domaene); Shipping px_yuv_to_rgba 1023.0 nur als Paritaets-Referenz dokumentiert',
                        'spatial_basis': 'real M1 MTLFXSpatialScaler BGR10A2Unorm/.hdr lossless RGB10 (no surrogate)'},
    }
    config = {'script': str(Path(__file__)), 'script_sha256': sha256_file(__file__), 'data_root': str(data), 'frames': a.frames,
              'clip_id': a.clip_id, 'split': a.split, 'source_start': a.source_start, 'color_range': a.color_range,
              'profile_sha256': sha256_file(profile_path), 'numpy': np.__version__, 'python': sys.version.split()[0],
              'torch_model_validation': model_val, 'pipeline_version': 'A64.20c-fixed-yuv10-normalization'}
    report = {'run_id': run_id, 'passed': all(c['ok'] for c in checks), 'checks_total': len(checks),
              'checks_failed': [c for c in checks if not c['ok']], 'duration_sec': round(time.time() - t0, 2),
              'frames_processed': len(frame_records), 'frames_expected': a.frames, 'alignment_pass': align_pass,
              'clip_id': a.clip_id, 'split': a.split,
              'all_checks_green': all(c['ok'] for c in checks), 'checks': checks[:24] + [c for c in checks if not c['ok']]}
    (outdir / 'manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    (outdir / 'config.json').write_text(json.dumps(config, indent=1), encoding='utf-8')
    (outdir / 'validation_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    sums = []
    for fn in ('manifest.json', 'config.json', 'validation_report.json'):
        sums.append('%s  %s' % (sha256_file(outdir / fn), fn))
    (outdir / 'SHA256SUMS').write_text('\n'.join(sums) + '\n', encoding='utf-8')
    print('PASS', report['passed'], 'frames', len(frame_records), 'checks', len(checks), 'alignment', align_pass, 'dur', report['duration_sec'], 'run', run_id)
    print('STATS', json.dumps({'stream_yprime': stats['stream_yprime'], 'shader_parity': stats['shader_parity']}))
    print('OUTDIR', outdir)
    if not report['passed']: sys.exit(2)


if __name__ == '__main__':
    main()
