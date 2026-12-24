import json, statistics, sys, hashlib
from pathlib import Path
from PIL import Image
import numpy as np
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
OUT = Path(r'E:\pxplay\work\out\a64')

def summ(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals: return None
    return {'n': len(vals), 'median': statistics.median(vals), 'mean': statistics.mean(vals), 'min': min(vals), 'max': max(vals)}

res = json.loads((OUT / 'a64_23_preview_test.json').read_text(encoding='utf-8'))
fr = json.loads((OUT / 'a64_23_freeze_ab.json').read_text(encoding='utf-8'))
summary = {'main_meta': {k: res.get(k) for k in ('started','finished','finished_main','pre_version','installed_6582','restored_version','stream_6582_off','test_prefs_applied','a64_ready','prefs_restored','after_6572_stream','final_prefs_check','after_6572_state','error')},
           'freeze_meta': {k: fr.get(k) for k in ('started','finished','installed','restored_version','after_6572_stream','after_6572_state','error','shot_a64_on','shot_spatial','shot_a64_on2')},
           'phases': {}, 'visual': {}}
print('=== MAIN TEST ===')
for tag in ('6572_baseline', '6582_off', '6582_a64'):
    sf = OUT / ('sample_%s.json' % tag)
    ep = OUT / ('perf_%s_end.json' % tag)
    ss = []; end = None
    if sf.exists():
        try: ss = json.loads(sf.read_text(encoding='utf-8')).get('samples') or []
        except Exception: pass
    if ep.exists():
        try: end = json.loads(ep.read_text(encoding='utf-8'))
        except Exception: pass
    ph = {'n_samples': len(ss), 'stats': {}}
    print('\n--', tag, 'n_samples', len(ss))
    for key in ('rP50','rP95','rP99','rMax','uniqProc','decFps','strictFps','memMB','thermal','fsDrop','slotSkip','avDrop','noFrame','edrCur','renderScalePct','bright'):
        s = summ([x.get(key) for x in ss])
        if s:
            ph['stats'][key] = s
            print('  %-12s median=%-8.3f mean=%-8.3f min=%-8.3f max=%-8.3f (n=%d)' % (key, s['median'], s['mean'], s['min'], s['max'], s['n']))
    if end:
        ph['perf_end'] = {k: end.get(k) for k in ('rP50','rP95','rP99','rMax','uniqProc','decFps','fsDrop','slotSkip','avDrop','noFrame','thermal','memMB','renderScalePct','edrCur','hdrLin','scalerMode','bright','linActive')}
        if end.get('a64'): ph['a64_end'] = end['a64']
        print('  perf_end:', json.dumps(ph['perf_end'], ensure_ascii=False))
        if ph.get('a64_end'):
            a = ph['a64_end']; ap = a.get('applied') or 0; ov = a.get('over33_33') or 0
            print('  a64_end: state=%s applied=%s bypassBusy=%s bypassErr=%s nonFiniteFrames=%s nonFinitePx=%s over33_33=%s (%.3f%%) totalP50=%.2f totalP95=%.2f totalP99=%.2f totalMax=%.2f inferP50=%.2f inferP95=%.2f inferP99=%.2f inferMax=%.2f loadMs=%.1f warmMs=%.1f warmPassMs=%s' % (
                a.get('state'), ap, a.get('bypassBusy'), a.get('bypassErr'), a.get('nonFiniteFrames'), a.get('nonFinitePx'), ov, (ov/ap*100 if ap else 0),
                a.get('totalP50', -1), a.get('totalP95', -1), a.get('totalP99', -1), a.get('totalMax', -1), a.get('inferP50', -1), a.get('inferP95', -1), a.get('inferP99', -1), a.get('inferMax', -1), a.get('loadMs', -1), a.get('warmMs', -1), a.get('warmPassMs')))
    summary['phases'][tag] = ph

print('\n=== FROZEN IMAGE A/B ===')
def load(name):
    im = Image.open(OUT / name).convert('RGB')
    if im.size == (2732, 2048): im = im.crop((0, 256, 2732, 1793))
    return im
def diffstats(a_nm, b_nm, label):
    pa, pb = OUT / a_nm, OUT / b_nm
    if not (pa.exists() and pb.exists()): print(label, 'missing'); return None
    a = np.asarray(load(a_nm), dtype=np.float32); b = np.asarray(load(b_nm), dtype=np.float32)
    d = np.abs(a - b)
    out = {'mean_abs': float(d.mean()), 'p95': float(np.percentile(d, 95)), 'p99': float(np.percentile(d, 99)), 'max': float(d.max()),
           'frac_gt1': float((d.max(axis=2) > 1).mean()), 'frac_gt4': float((d.max(axis=2) > 4).mean()), 'frac_gt8': float((d.max(axis=2) > 8).mean()),
           'mean_rgb_a': [float(x) for x in a.mean(axis=(0,1))], 'mean_rgb_b': [float(x) for x in b.mean(axis=(0,1))], 'mean_diff_rgb': [float(x) for x in (b-a).mean(axis=(0,1))]}
    print('%-30s mean_abs=%.4f p95=%.2f p99=%.2f max=%.0f frac>1=%.5f frac>4=%.5f frac>8=%.6f meanRGBdiff=%s' % (label, out['mean_abs'], out['p95'], out['p99'], out['max'], out['frac_gt1'], out['frac_gt4'], out['frac_gt8'], [round(x,3) for x in out['mean_diff_rgb']]))
    return out
summary['visual']['frozen_a64_vs_spatial'] = diffstats('shot_freeze_a64_on.png', 'shot_freeze_spatial.png', 'frozen a64 vs spatial')
summary['visual']['frozen_a64_vs_a64_repeat'] = diffstats('shot_freeze_a64_on.png', 'shot_freeze_a64_on2.png', 'frozen a64 vs a64 repeat')
summary['visual']['live_off_vs_a64'] = diffstats('shot_6582_off_a.png', 'shot_a64_live_a.png', 'live off_a vs a64_live_a')
summary['visual']['live_6572_vs_6582off'] = diffstats('shot_6572_a.png', 'shot_6582_off_a.png', 'live 6572_a vs 6582off_a')

# hashes of deliverables
for p in [Path(r'E:\pxplay\work\out\PlayNation-6582-signed.ipa'), Path(r'E:\pxplay\work\out\a64\PlayNation-6582-unsigned-patched.ipa'), Path(r'E:\pxplay\playnation\PlayNation-6582.ipa')]:
    if p.exists():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        summary.setdefault('files', {})[str(p)] = {'bytes': p.stat().st_size, 'sha256': h}
        print('FILE', p, p.stat().st_size, h)
(OUT / 'a64_23_preview_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
print('saved', OUT / 'a64_23_preview_summary.json')
