"""A64.8: Deterministische Offline-Datenpipeline + harte Validierung (DVB60-Fixture).
Kein Training, kein CoreML-Export, kein Shipping. Erzeugt Manifest/Konfiguration/Frame-Mapping/
Validierungsbericht + SHA256SUMS; optional --materialize-dir (standardmaessig AUS, kein grosser Dump).
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

W, H = 1920, 1080; OW, OH = 2732, 1537; LOWW, LOWH = 960, 540
YBYTES = W * H * 2; CCE = (W // 2) * (H // 2) * 2; FRAME_IN = YBYTES + 2 * CCE
REF_FRAME_BYTES = OW * OH * 3 * 2; SP_FRAME_BYTES = OW * OH * 4
RES = 0.12; NF = 60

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

def decode_stream_frame(raw_u16):
    Y = raw_u16[:W * H].reshape(H, W).astype(np.float32)
    U = raw_u16[W * H:W * H + (W // 2) * (H // 2)].reshape(H // 2, W // 2).astype(np.float32)
    V = raw_u16[W * H + (W // 2) * (H // 2):].reshape(H // 2, W // 2).astype(np.float32)
    # Shipping px_yuv_to_rgba (tenBit=1, use2020=1, chromaMode=0, jit=0); Chroma bilinear half-pixel
    yy = (Y * 1023.0 - 64.0) / 876.0
    cb = (bilinear_resize(U, H, W) * 1023.0 - 512.0) / 896.0
    cr = (bilinear_resize(V, H, W) * 1023.0 - 512.0) / 896.0
    r = np.clip(yy + 1.4746 * cr, 0.0, 1.0)
    g = np.clip(yy - 0.1646 * cb - 0.5714 * cr, 0.0, 1.0)
    b = np.clip(yy + 1.8814 * cb, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return luma_yprime(rgb), rgb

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
    a = ap.parse_args()
    data = Path(a.data_root); repo = Path(a.repo_root); outroot = Path(a.out_root)
    run_id = time.strftime('%Y%m%d_%H%M%S'); outdir = outroot / ('a648_' + run_id); outdir.mkdir(parents=True, exist_ok=True)
    checks = []
    def check(name, ok, detail=''):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        if not ok: raise RuntimeError('VALIDATION FAIL: %s %s' % (name, detail))
    profile_path = repo / 'tools/A64Train/v1_data_profile.json'
    addendum_path = repo / 'tools/A64Train/v1_schema_addendum1.md'
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    check('profile_schema', profile.get('schema') == 'pylux.a64.v1.data_profile' and profile.get('version') == '1.0-frozen')
    check('addendum_present', addendum_path.exists())
    ts = profile['tensor_schema']
    check('tensor_shapes', ts['input_shape'] == [1, 5, 540, 960] and ts['target_shape'] == [1, 4, 540, 960] and ts['output_shape'] == [1, 5, 540, 960])
    check('dtypes_fp16', ts['input_dtype'] == 'float16' and ts['target_dtype'] == 'float16')
    # Provenance / Lizenz / Hashes (DVB CC BY 4.0; Quelle + Fixture)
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
        'color_space': 'BT.2020nc', 'transfer_function': 'SMPTE_ST_2084_PQ (PQ10)', 'range': 'Video/Limited (YUV)',
        'bit_depth': 10, 'pixel_format': 'yuv420p10le', 'frame_mapping': 'source frames 1500..1559, 50 fps PTS/display order; index 0..59',
        'split': 'fixture_regression', 'allowed_fixture': True, 'for_training_now': False,
    }
    # Data loop (streaming; kein grosser Dump)
    fs = open(src_files['stream_yuv'], 'rb'); fr = open(src_files['reference_rgb48'], 'rb'); fp = open(src_files['spatial_rgb10'], 'rb')
    f_in = open(src_files['stream_yuv'], 'rb'); f_ref = open(src_files['reference_rgb48'], 'rb'); f_sp = open(src_files['spatial_rgb10'], 'rb')
    frame_records = []; ref_ds_l = []; sp_ds_l = []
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
        check('yuv10_range_%03d' % i, int(y_raw.max()) <= 1023 and int(u_raw.max()) <= 1023 and int(v_raw.max()) <= 1023, '10-bit overflow')
        stream_y, _ = decode_stream_frame(raw16)
        check('stream_finite_%03d' % i, bool(np.isfinite(stream_y).all()))
        ref = rraw.astype(np.float32) / 65535.0
        check('ref_finite_%03d' % i, bool(np.isfinite(ref).all()) and float(ref.min()) >= 0.0 and float(ref.max()) <= 1.0)
        ref_y = luma_yprime(ref)
        sp_y, arange = decode_spatial_frame(spack)
        check('spatial_finite_%03d' % i, bool(np.isfinite(sp_y).all()) and arange == (3, 3), 'alpha=%s' % (arange,))
        # Target exakt A64.7d/7e
        tgt_hi = np.clip(ref_y - sp_y, -RES, RES)
        tgt_low = pixel_unshuffle2(bilinear_resize(tgt_hi, H, W)).astype(np.float16)
        # Input schema: 4x unshuffle(stream Y') + guidance (Spatial Y' -> 960x540 bilinear)
        in4 = pixel_unshuffle2(stream_y)
        guide = bilinear_resize(sp_y, LOWH, LOWW)
        inp = np.concatenate([in4, guide[None, ...]], axis=0).astype(np.float16)
        check('input_shape_%03d' % i, inp.shape == (5, LOWH, LOWW) and inp.dtype == np.float16)
        check('target_shape_%03d' % i, tgt_low.shape == (4, LOWH, LOWW) and tgt_low.dtype == np.float16)
        check('input_finite_%03d' % i, bool(np.isfinite(inp).all()))
        check('target_finite_range_%03d' % i, bool(np.isfinite(tgt_low).all()) and float(np.abs(tgt_low.astype(np.float32)).max()) <= RES + 2e-4, 'max=%.5f' % float(np.abs(tgt_low.astype(np.float32)).max()))
        res_abs = float(np.abs(tgt_low.astype(np.float32)).mean()); check('target_nonzero_%03d' % i, res_abs > 1e-5)
        h_in = hashlib.sha256(inp.tobytes()).hexdigest(); h_tg = hashlib.sha256(tgt_low.tobytes()).hexdigest()
        rec = {'frame_id': i, 'source_frame_index': 1500 + i, 'stream_offset_bytes': i * FRAME_IN,
               'ref_offset_bytes': i * REF_FRAME_BYTES, 'spatial_offset_bytes': i * SP_FRAME_BYTES,
               'stream_y_min': int(y_raw.min()), 'stream_y_max': int(y_raw.max()),
               'input_sha256': h_in, 'target_sha256': h_tg,
               'input_min': float(inp.min()), 'input_max': float(inp.max()),
               'target_abs_mean': round(res_abs, 6), 'target_min': float(tgt_low.min()), 'target_max': float(tgt_low.max()),
               'residual_clamped_frac': round(float((np.abs(ref_y - sp_y) > RES).mean()), 6)}
        frame_records.append(rec)
        ref_ds_l.append(bilinear_resize(ref_y, OH // 4, OW // 4)); sp_ds_l.append(bilinear_resize(sp_y, OH // 4, OW // 4))
        if out_mat:
            np.save(out_mat / ('input_%03d.npy' % i), inp); np.save(out_mat / ('target_%03d.npy' % i), tgt_low)
        if (i + 1) % 10 == 0: print('frame', i + 1, '/', a.frames, 'res_abs', round(res_abs, 6), flush=True)
    for f in (fs, fr, fp, f_in, f_ref, f_sp): f.close()
    check('all_frames_present', len(frame_records) == a.frames and len({r['frame_id'] for r in frame_records}) == a.frames)
    check('unique_input', len({r['input_sha256'] for r in frame_records}) == a.frames)
    check('unique_target', len({r['target_sha256'] for r in frame_records}) == a.frames)
    # Frame alignment all 60: aligned residual must be lower than +-1 neighbor on 1/4 downsampled luma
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
    # Output-/Masken-Validierung mit bestehendem V1-Modell (Addendum 1), falls PyTorch verfuegbar
    model_val = None
    try:
        import torch
        sys.path.insert(0, str(Path(repo) / 'tools/A64Train')); sys.path.insert(0, str(Path(repo) / 'ml_a64'))
        import importlib.util
        spec = importlib.util.spec_from_file_location('a64_model_v1', str(Path(r'E:\pxplay\work\ml_a64\a64_model_v1.py') if os.path.exists('/mnt/c') else ''))
        # Modellcode liegt im Workspace (nicht zwingend im Repo): Fallback ueber bekanntes File
        mp = Path('/mnt/e/pxplay/work/ml_a64/a64_model_v1.py')
        if not mp.exists(): raise FileNotFoundError(mp)
        spec = importlib.util.spec_from_file_location('a64_model_v1', str(mp)); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        net = mod.A64ResidualV1().eval(); net.load_state_dict(torch.load('/mnt/e/pxplay/work/ml_a64/A64ResidualV1_init.pt', map_location='cpu'))
        with torch.no_grad():
            x = torch.from_numpy(np.load(out_mat / 'input_000.npy') if out_mat and (out_mat / 'input_000.npy').exists() else np.zeros((5, LOWH, LOWW), dtype=np.float16)).float()[None]
            o = net(x)
            res = o[:, :4]; mask = o[:, 4:5]; eff = mask * res
            model_val = {'output_shape': list(o.shape), 'finite': bool(torch.isfinite(o).all()),
                         'residual_max_abs': float(res.abs().max()), 'mask_min': float(mask.min()), 'mask_max': float(mask.max()),
                         'effective_max_abs': float(eff.abs().max()),
                         'addendum_formula_ok': bool(torch.isfinite(o).all() and float(res.abs().max()) <= RES + 1e-3 and float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0)}
        check('model_output_mask_schema', model_val['output_shape'] == [1, 5, LOWH, LOWW] and model_val['addendum_formula_ok'], json.dumps(model_val))
    except Exception as e:
        model_val = {'skipped': str(e)}
    # manifest/config/report
    manifest = {
        'run_id': run_id, 'schema': 'pylux.a64.pipeline_run', 'profile': {'file': str(profile_path), 'sha256': sha256_file(profile_path), 'version': profile['version']},
        'addendum_sha256': sha256_file(addendum_path), 'source': source_manifest,
        'source_files_sha256': sha_src, 'source_sizes': sizes,
        'frames': {'count': a.frames, 'frame_mapping': 'index 0..59 = source frames 1500..1559 (DVB 50 fps PTS/display order)',
                   'split': 'fixture_regression', 'records': frame_records},
        'materialize_dir': str(out_mat) if out_mat else None,
        'determinism': {'resize': 'half-pixel bilinear align_corners=False (torch-equivalent)', 'luma': 'BT.2020 NCL Yprime on PQ RGB',
                        'yuv_to_rgb': 'px_yuv_to_rgba tenBit=1 use2020=1 chromaMode=0 jit=0; clamp 0..1; full-range normalized RGB texture',
                        'spatial_basis': 'real M1 MTLFXSpatialScaler BGR10A2Unorm/.hdr lossless RGB10 (no surrogate)'},
    }
    config = {'script': str(Path(__file__)), 'script_sha256': sha256_file(__file__), 'data_root': str(data), 'frames': a.frames,
              'profile_sha256': sha256_file(profile_path), 'numpy': np.__version__, 'python': sys.version.split()[0],
              'torch_model_validation': model_val}
    report = {'run_id': run_id, 'passed': all(c['ok'] for c in checks), 'checks_total': len(checks),
              'checks_failed': [c for c in checks if not c['ok']], 'duration_sec': round(time.time() - t0, 2),
              'frames_processed': len(frame_records), 'frames_expected': a.frames, 'alignment_pass': align_pass,
              'all_checks_green': all(c['ok'] for c in checks), 'checks': checks[:20] + [c for c in checks if not c['ok']]}
    (outdir / 'manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    (outdir / 'config.json').write_text(json.dumps(config, indent=1), encoding='utf-8')
    (outdir / 'validation_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    sums = []
    for fn in ('manifest.json', 'config.json', 'validation_report.json'):
        sums.append('%s  %s' % (sha256_file(outdir / fn), fn))
    (outdir / 'SHA256SUMS').write_text('\n'.join(sums) + '\n', encoding='utf-8')
    print('PASS', report['passed'], 'frames', len(frame_records), 'checks', len(checks), 'alignment', align_pass, 'dur', report['duration_sec'], 'run', run_id)
    print('OUTDIR', outdir)
    if not report['passed']: sys.exit(2)

if __name__ == '__main__':
    main()
