import json
from pathlib import Path
ROOT = Path('/mnt/f/a64data/iq003/iq004')
d = json.loads((ROOT / 'offline_all.json').read_text())
NAMES = ['Bonfire', 'Chasing4', 'CourtYard', 'Daylight1', 'firework', 'Flowers', 'football1', 'Furniture', 'Porsche']
for n in NAMES:
    r = d[n]; m = r['methods']
    print(n, r['split'], 'lanc', round(m['lanczos']['psnr_db'], 3), 'easu_pq', round(m['easu_pq']['psnr_db'], 3), 'd', round(m['easu_pq']['psnr_gain_vs_lanczos_db'], 3), 'hfR', round(m['easu_pq']['hf_err_ratio_vs_lanczos'], 3), 'grad', round(m['easu_pq']['grad_ratio_vs_target'], 3), 'edge', round(m['easu_pq']['edge_sharpness_ratio'], 3), 'halo95', round(m['easu_pq']['halo_p95'], 3),
          '| lin', round(m['easu_lin']['psnr_db'], 3), 'd', round(m['easu_lin']['psnr_gain_vs_lanczos_db'], 3), 'hfR', round(m['easu_lin']['hf_err_ratio_vs_lanczos'], 3), 'flickR', round(m['easu_lin']['flicker_ratio_vs_lanczos'], 3))
for meth in ['lanczos', 'easu_pq', 'easu_lin']:
    for split, names in [('test', ['Flowers', 'Porsche']), ('all', NAMES)]:
        vals = {k: sum(d[n]['methods'][meth][k] for n in names) / len(names) for k in ['psnr_db', 'hf_err_ratio_vs_lanczos', 'hf_err_reduction_pct', 'grad_ratio_vs_target', 'edge_sharpness_ratio', 'halo_p95', 'halo_mean', 'flicker_ratio_vs_lanczos'] if k in d[names[0]]['methods'][meth]}
        print(meth, split, {k: round(v, 4) for k, v in vals.items()})
print('lanczos test flick ratios', [d[n]['methods']['lanczos'].get('flicker_ratio_vs_lanczos') for n in ['Flowers', 'Porsche']])
print('flicker raw', {n: d[n]['flicker'] for n in ['Flowers', 'Porsche']})
