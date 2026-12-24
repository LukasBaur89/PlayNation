# -*- coding: utf-8 -*-
"""A64.20c: Nach der Regeneration neue Tensoren vs. Legacy pruefen + Reportdaten sammeln."""
import json, hashlib, glob, os
from pathlib import Path
import numpy as np
NEW = Path('/mnt/e/pxplay/work/a64_materialized')
LEG = Path('/mnt/e/pxplay/work/a64_materialized_legacy_bad_yuv_normalization')
RUNS = Path('/mnt/f/a64data/pipeline_runs')
SPLITS = [('dvb_holdout12', 12, 'holdout', 2500), ('dvb_holdoutA', 12, 'holdout', 1700), ('dvb_holdoutB', 12, 'holdout', 2000),
          ('dvb_holdoutC', 12, 'holdout', 2900), ('dvb_holdoutE', 12, 'holdout', 1600), ('dvb_holdoutF', 12, 'holdout', 1650),
          ('dvb_holdoutG', 12, 'holdout', 1750), ('dvb_holdoutH', 12, 'holdout', 1900), ('dvb_holdoutI', 12, 'holdout', 2100),
          ('dvb60', 60, 'fixture_regression', 1500)]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()
out = {'splits': {}, 'legacy_checks': {}}
allc0 = []; allg = []
for name, n, split, start in SPLITS:
    dd = NEW / name; ld = LEG / name
    frames = sorted(dd.glob('input_*.npy'))
    assert len(frames) == n, (name, len(frames))
    same_guide = 0; same_target = 0; maxdiff_guide = 0.0; maxdiff_tgt = 0.0; n = len(frames)
    new_c0_top2 = []; new_c0_unique = []; new_stream_stats = []; leg_c0_top2 = []
    for i in range(n):
        a = np.load(dd / ('input_%03d.npy' % i)); b = np.load(dd / ('target_%03d.npy' % i))
        la = np.load(ld / ('input_%03d.npy' % i)); lb = np.load(ld / ('target_%03d.npy' % i))
        dg = float(np.abs(a[4].astype(np.float32) - la[4].astype(np.float32)).max())
        dtg = float(np.abs(b.astype(np.float32) - lb.astype(np.float32)).max())
        maxdiff_guide = max(maxdiff_guide, dg); maxdiff_tgt = max(maxdiff_tgt, dtg)
        if np.array_equal(a[4], la[4]): same_guide += 1
        if np.array_equal(b, lb): same_target += 1
        ch0 = a[0].astype(np.float32); vals, cnts = np.unique(a[0], return_counts=True)
        new_c0_unique.append(int(vals.size)); new_c0_top2.append(float(np.sort(cnts)[-2:].sum()) / ch0.size)
        lch0 = la[0].astype(np.float32); lv, lc = np.unique(la[0], return_counts=True)
        leg_c0_top2.append(float(np.sort(lc)[-2:].sum()) / lch0.size)
        new_stream_stats.append((float(ch0.mean()), float(ch0.std()), float(ch0.min()), float(ch0.max())))
        allc0.append(ch0.reshape(-1)[::97].copy()); allg.append(a[4].astype(np.float32).reshape(-1)[::97].copy())
    out['legacy_checks'][name] = {'frames_with_identical_guide': same_guide, 'frames_with_identical_target': same_target,
                                  'maxdiff_guide': maxdiff_guide, 'maxdiff_target': maxdiff_tgt,
                                  'legacy_ch0_top2_frac_mean': float(np.mean(leg_c0_top2))}
    out['splits'][name] = {'frames': n, 'split': split, 'source_start': start,
                           'new_ch0_unique_min': int(min(new_c0_unique)), 'new_ch0_top2_max': float(max(new_c0_top2)),
                           'new_ch0_mean': float(np.mean([x[0] for x in new_stream_stats])), 'new_ch0_std': float(np.mean([x[1] for x in new_stream_stats])),
                           'new_ch0_min': float(min(x[2] for x in new_stream_stats)), 'new_ch0_max': float(max(x[3] for x in new_stream_stats)),
                           'legacy_ch0_top2_mean': float(np.mean(leg_c0_top2))}
# aggregate holdout vs fixture stats from new tensors
def corr(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    return float(np.corrcoef(a, b)[0, 1])
allc0 = np.concatenate(allc0); allg = np.concatenate(allg)
out['new_aggregate'] = {'samples': int(allc0.size), 'stream_ch0_mean': float(allc0.mean()), 'stream_ch0_std': float(allc0.std()),
                        'stream_ch0_min': float(allc0.min()), 'stream_ch0_max': float(allc0.max()), 'corr_ch0_guide': corr(allc0, allg)}
hist, edges = np.histogram(allc0, bins=32, range=(0.0, 1.0))
out['new_aggregate']['hist_ch0_32bin_0_1'] = hist.tolist()
# neueste pipeline runs je clip (nach A64.20c-Zeitstempel sortiert, nur die mit pipeline_version A64.20c)
runs = []
for rp in sorted(RUNS.glob('a648_*')):
    mp = rp / 'manifest.json'
    if not mp.exists(): continue
    try:
        m = json.loads(mp.read_text(encoding='utf-8'))
    except Exception:
        continue
    if (m.get('source') or {}).get('pipeline_version') != 'A64.20c-fixed-yuv10-normalization':
        continue
    runs.append({'run_id': rp.name, 'clip_id': m['source'].get('clip_id'), 'split': m['source'].get('split'),
                 'frames': m['frames']['count'], 'manifest_sha256': sha(mp), 'config_sha256': sha(rp / 'config.json'),
                 'report_sha256': sha(rp / 'validation_report.json'),
                 'source_files_sha256': m.get('source_files_sha256'),
                 'shader_parity': (m.get('statistics') or {}).get('shader_parity'),
                 'stream_yprime': (m.get('statistics') or {}).get('stream_yprime'),
                 'hists': (m.get('statistics') or {}).get('hists')})
out['pipeline_runs'] = runs
Path('/mnt/e/pxplay/work/out/a64/a64_20c_verify.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print(json.dumps({k: v for k, v in out.items() if k != 'pipeline_runs'}, indent=1)[:6000])
print('RUNS', len(runs))
for r in runs:
    print(r['run_id'], r['clip_id'], r['split'], r['frames'], 'shaderMaxPre', r['shader_parity']['a64_pre_max_abs'], 'shipMax', r['shader_parity']['ship_shader_max_abs'])
