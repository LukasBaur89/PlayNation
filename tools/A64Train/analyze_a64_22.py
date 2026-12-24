import json, glob, hashlib, statistics as st
from pathlib import Path
OUT = Path(r'E:\pxplay\work\out\a64'); TR = Path(r'E:\pxplay\work\a64_training')
runs = []
for v in ('V1', 'V2'):
    for s in (20261221, 20261222, 20261223):
        d = TR / ('%s_%d' % (v.lower(), s)); r = json.loads((d / ('run_%s_s%d.json' % (v, s))).read_text(encoding='utf-8'))['config']
        ev = r['evals']; best = r['checkpoint_best']
        runs.append({'variant': v, 'seed': s, 'best_step': best['step'], 'best_dev_mae': best['mae'], 'best_dev_rel': 1.0 - best['mae'] / ev[0]['mean_group_zero_baseline'],
                     'best_ckpt': best['ckpt'], 'best_ckpt_sha256': best['sha256'], 'stopped_reason': r['stopped_reason'], 'duration_s': r['duration_s'],
                     'init_mae': ev[0]['mean_group_mae'], 'zero_baseline': ev[0]['mean_group_zero_baseline'], 'loss_first': r['loss_first'], 'loss_last': r['loss_last'],
                     'step_ms_p50': r['step_ms_p50'], 'nonfinite': r['nonfinite_steps'], 'init_check': r['init_pair_check'], 'init': r['init'], 'schedule_sha256': r['schedule_sha256'],
                     'first_samples': r['schedule_first_samples'], 'eval_steps': [e['step'] for e in ev], 'eval_mae': [e['mean_group_mae'] for e in ev],
                     'group_mae_final': {g['group']: g['mae_effective'] for g in ev[-1]['groups']},
                     'group_zero_baseline': {g['group']: g['mae_zero_baseline'] for g in ev[-1]['groups']}})
# pair consistency checks
pairs = {}
for s in (20261221, 20261222, 20261223):
    a = next(r for r in runs if r['variant'] == 'V1' and r['seed'] == s); b = next(r for r in runs if r['variant'] == 'V2' and r['seed'] == s)
    pairs[str(s)] = {'shared_init_identical': a['init_check']['shared_hidden_and_residual_bitidentical'] and b['init_check']['shared_hidden_and_residual_bitidentical'] and a['init_check']['v1_state_sha256'] == b['init_check']['v1_state_sha256'] and a['init_check']['v2_state_sha256'] == b['init_check']['v2_state_sha256'],
                     'v1_state_sha256': a['init_check']['v1_state_sha256'], 'v2_state_sha256': a['init_check']['v2_state_sha256'], 'mask_sha256': a['init_check']['mask_channel_sha256'],
                     'schedule_hash_same': a['schedule_sha256'] == b['schedule_sha256'], 'schedule_sha256': a['schedule_sha256'], 'first_samples_same': a['first_samples'] == b['first_samples']}
blind = json.loads((OUT / 'a64_22_blind_eval.json').read_text(encoding='utf-8'))
summ = {}
for v in ('V1', 'V2'):
    rr = [r for r in runs if r['variant'] == v]
    dev_mae = [r['best_dev_mae'] for r in rr]; dev_rel = [r['best_dev_rel'] for r in rr]
    bg = [x for x in blind['runs'] if x['variant'] == v]
    b_mae = [x['blind']['mean_group_mae'] for x in bg]; b_rel = [x['blind']['rel_improvement_vs_zero_mean_groups'] for x in bg]
    summ[v] = {'dev_mae_mean': st.mean(dev_mae), 'dev_mae_std': st.pstdev(dev_mae), 'dev_rel_mean': st.mean(dev_rel), 'dev_rel_min': min(dev_rel), 'dev_rel_max': max(dev_rel),
               'blind_mae_mean': st.mean(b_mae), 'blind_mae_std': st.pstdev(b_mae), 'blind_rel_mean': st.mean(b_rel), 'blind_rel_min': min(b_rel), 'blind_rel_max': max(b_rel),
               'blind_zero_baseline': blind['runs'][0]['blind']['mean_group_zero_baseline'],
               'blind_per_group_mean': blind['summary_by_variant'][v]['per_group_mean']}
# improvement slope last 1000 steps (evals every 250)
for r in runs:
    r['last1000_delta_mae'] = r['eval_mae'][-1] - r['eval_mae'][-5]  # steps 8000 - 7000
out = {'schema': 'a64.22_results_summary', 'protocol': 'A64.22', 'runs': runs, 'pair_checks': pairs, 'variant_summary': summ,
       'blind_eval_file': 'a64_22_blind_eval.json', 'blind_freeze_sha256': blind['blind_freeze_sha256']}
(OUT / 'a64_22_summary.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print('=== runs')
for r in runs: print('%-2s %d best_step=%d dev_mae=%.6f rel=%.4f loss=%.5f->%.5f dur=%.0fs p50=%.1fms last1000_delta=%.6f' % (r['variant'], r['seed'], r['best_step'], r['best_dev_mae'], r['best_dev_rel'], r['loss_first'], r['loss_last'], r['duration_s'], r['step_ms_p50'], r['last1000_delta_mae']))
print('=== pair_checks'); [print(k, v) for k, v in pairs.items()]
print('=== summary'); print(json.dumps(summ, indent=1))
print('=== blind per seed rel:')
for x in blind['runs']: print(x['variant'], x['seed'], round(x['blind']['mean_group_mae'], 6), round(x['blind']['rel_improvement_vs_zero_mean_groups'], 4))
