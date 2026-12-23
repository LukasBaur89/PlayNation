import json, hashlib, statistics as st
from pathlib import Path
OUT = Path(r'E:\pxplay\work\out\a64'); TR = Path(r'E:\pxplay\work\a64_training23')
runs = []
for s in (20261221, 20261222, 20261223):
    c = json.loads((TR / ('v2_%d' % s) / ('run_V2_s%d.json' % s)).read_text(encoding='utf-8'))['config']
    b = c['checkpoint_best']; ev = c['evals']
    runs.append({'seed': s, 'stopped_reason': c['stopped_reason'], 'best_step': b['step'], 'best_dev_mae': b['mae'], 'best_rel': 1.0 - b['mae'] / ev[0]['mean_group_zero_baseline'],
                 'best_ckpt': b['ckpt'], 'best_ckpt_sha256': b['sha256'], 'init_mae': ev[0]['mean_group_mae'], 'zero_baseline': ev[0]['mean_group_zero_baseline'], 'init_state_sha256': c['init_state_sha256'],
                 'init_seed': c['init_seed'], 'sample_seed': c['sample_seed'], 'schedule_sha256': c['schedule_sha256'], 'first_samples': c['schedule_first_samples'],
                 'loss_first': c['loss_first'], 'loss_last': c['loss_last'], 'step_ms_p50': c['step_ms_p50'], 'step_ms_p95': c['step_ms_p95'], 'duration_s': c['duration_s'], 'nonfinite': c['nonfinite_steps'],
                 'eval_steps': [e['step'] for e in ev], 'eval_mae': [e['mean_group_mae'] for e in ev],
                 'group_mae_best': {g['group']: g['mae_effective'] for g in b['metrics']['groups']},
                 'group_zero': {g['group']: g['mae_zero_baseline'] for g in b['metrics']['groups']},
                 'worst_frame_best': b['metrics']['worst_frame_mae'], 'last1000_delta': ev[-1]['mean_group_mae'] - next((e['mean_group_mae'] for e in ev if e['step'] == b['step'] + 1000), ev[-1]['mean_group_mae']) if any(e['step'] == b['step'] + 1000 for e in ev) else None})
comp = json.loads((OUT / 'a64_23_dev_comparison.json').read_text(encoding='utf-8'))
summ = {'A64.23_V2': {'dev240_mae_mean': st.mean(r['best_dev_mae'] for r in runs), 'dev240_mae_std': st.pstdev([r['best_dev_mae'] for r in runs]),
                      'dev240_rel_mean': st.mean(r['best_rel'] for r in runs), 'dev240_rel_min': min(r['best_rel'] for r in runs), 'dev240_rel_max': max(r['best_rel'] for r in runs),
                      'zero_baseline': runs[0]['zero_baseline']},
        'old_A64.22': comp['summary']['old_22'], 'new_A64.23': comp['summary']['new_23_v2']}
out = {'schema': 'a64.23_training_results', 'protocol': 'A64.23', 'runs': runs, 'summary': summ,
       'compare_file': 'a64_23_dev_comparison.json', 'blind_note': 'A64.23 Blind nicht erneut ausgewertet (alte materialisierte Blind-Einzelclips beim Aufraeumen entfernt; Sol Levante vorhanden); historische Blind-Eval A64.22 unveraendert.'}
(OUT / 'a64_23_summary.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
for r in runs: print(r['seed'], r['stopped_reason'], 'best_step', r['best_step'], 'best mae %.7f rel %.5f init %.7f loss %.5f->%.5f p50 %.1f dur %.0f' % (r['best_dev_mae'], r['best_rel'], r['init_mae'], r['loss_first'], r['loss_last'], r['step_ms_p50'], r['duration_s']))
print(json.dumps(summ, indent=1))
