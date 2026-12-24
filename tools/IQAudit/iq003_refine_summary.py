import json
from pathlib import Path
ROOT = Path('/mnt/f/a64data/iq003')
d = json.loads((ROOT / 'temporal_refine.json').read_text())
NAMES = list(d.keys())
bo = {}; bf = {}
for n in NAMES:
    c = d[n]
    o_best = max(((v['psnr_gain_vs_lanczos'], k, v) for k, v in c['configs'].items() if k.startswith('oracle')), key=lambda x: x[0])
    f_best = max(((v['psnr_gain_vs_lanczos'], k, v) for k, v in c['configs'].items() if k.startswith('flow')), key=lambda x: x[0])
    bo[n] = (o_best[0], o_best[1], o_best[2]['hf_err_ratio_vs_lanczos'], o_best[2]['grad_ratio'])
    bf[n] = (f_best[0], f_best[1], f_best[2]['hf_err_ratio_vs_lanczos'], f_best[2]['grad_ratio'])
    print(n, 'oracle', o_best[1], round(o_best[0], 4), 'hf_ratio', round(o_best[2]['hf_err_ratio_vs_lanczos'], 4), 'grad', round(o_best[2]['grad_ratio'], 4),
          '| flow', f_best[1], round(f_best[0], 4), 'hf_ratio', round(f_best[2]['hf_err_ratio_vs_lanczos'], 4))
print('mean oracle best gain', round(sum(v[0] for v in bo.values()) / len(bo), 4), 'min', round(min(v[0] for v in bo.values()), 4), 'max', round(max(v[0] for v in bo.values()), 4))
print('mean flow best gain', round(sum(v[0] for v in bf.values()) / len(bf), 4), 'min', round(min(v[0] for v in bf.values()), 4), 'max', round(max(v[0] for v in bf.values()), 4))
print('oracle clips >= +0.2 dB:', [n for n, v in bo.items() if v[0] >= 0.2], 'positive:', [n for n, v in bo.items() if v[0] > 0])
print('flow clips >= +0.2 dB:', [n for n, v in bf.items() if v[0] >= 0.2], 'positive:', [n for n, v in bf.items() if v[0] > 0])
# per fixed config aggregate for oracle and flow
for variant in ('oracle', 'flow'):
    print('---', variant)
    for cfg in d[NAMES[0]]['configs']:
        if not cfg.startswith(variant): continue
        gains = [d[n]['configs'][cfg]['psnr_gain_vs_lanczos'] for n in NAMES]
        hfr = [d[n]['configs'][cfg]['hf_err_ratio_vs_lanczos'] for n in NAMES]
        print(cfg, 'mean gain', round(sum(gains) / len(gains), 4), 'min', round(min(gains), 4), 'max', round(max(gains), 4), 'mean hf ratio', round(sum(hfr) / len(hfr), 4))
